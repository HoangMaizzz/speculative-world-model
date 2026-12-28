"""MimirDraft, test 4: target Qwen2.5-32B-Instruct on one NVIDIA GB10 (DGX Spark). Drafter Qwen2.5-1.5B-Instruct.

  check     GPU, compiler, free memory and disk; no model is loaded
  download  both models at their pinned revisions (about 69 GB; resumes)
  run       calib: 20 dev prompts -> forecast.json, written once, before the first main prompt
            main: 100 prompts of test 1 (the first 50 of MATH-500 and of GSM8K), then the results ZIP

Six arms per prompt in a Williams order: target alone, fixed 32, fixed 64, bucket 64, MimirDraft 32, MimirDraft 64. The stores hold
the 3,016 texts of the earlier sessions, that is outputs of the 7B target. Greedy, up to 256 new tokens, no quantization.
Both models run in FP16. If the target gives non-finite logits in FP16 it is reloaded in BF16, its published format, and the
near-tie limit becomes 1.0 (the same eight steps between neighbouring numbers at logits of 16 to 32); the manifest says which.
Everything resumes at the first unfinished prompt: run the same command again.
Predictions: docs/MEMORY_E2E_PREDICTIONS.vi.md, P114, P132-P135. Scoring: mimir_score4.py."""

import argparse
import gc
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import threading
from time import perf_counter, sleep, strftime
from zipfile import ZipFile

import mimir_session as session
from mimir_session import LIMIT, TARGET, pack, phase

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"gb10"))
ARCHIVE = "gb10_test4_results.zip"
DRAFTER, BIG_TARGET = "Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-32B-Instruct"
REVISIONS = {DRAFTER: "989aa7980e4cf806f80c7fef2b1adb7bc71aa306", BIG_TARGET: "5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd"}
FILES = ["*.json", "*.safetensors", "*.txt"]
CALIB, MAIN = 10, 50            # prompts per dataset
NEED_MEMORY_GB, NEED_DISK_GB = 80, 75
CALLS_SAVED = .14               # mimir64 against fixed32 on the same 100 prompts with the 7B target (session 1, T4): 13.997%
NEAR_TIE = dict(float16=.125, bfloat16=1.)


def first_of_each(prompts, count):
    seen, out = {}, []
    for item in prompts:
        seen[item[1]] = seen.get(item[1], 0) + 1
        if seen[item[1]] <= count:
            out.append(item)
    assert set(seen) == {"math500", "gsm8k"} and len(out) == 2 * count
    return out


def workload():
    """calibration prompts, main prompts [(id, dataset, tokens)], store texts, EOS ids"""
    main, documents, eos, models, _ = session.workload()
    assert models[DRAFTER] == REVISIONS[DRAFTER]
    with ZipFile(ROOT/"experiments/archive/drafter_swap_100_new_results.zip") as z:
        dev = [(p["id"], p["dataset"], p["prompt_tokens"]) for p in json.loads(z.read("manifest.json"))["prompts"]]
    assert not {i for i, _, _ in dev} & {i for i, _, _ in main}
    return first_of_each(dev, CALIB), first_of_each(main, MAIN), documents, eos


def forecast(rows):
    """Costs, calls and speeds of the calibration prompts, carried over to the main prompts unchanged (P114), and the gain of
    mimir64 over fixed32 from the calibrated drafter share and the calls saved in session 1 (P134)."""
    from mimir_score import column
    out = {}
    for arm in rows[0]["runs"]:
        x = {f: float(column(rows, arm, f).sum()) for f in ("tokens", "wall_ms", "draft_ms", "verify_ms", "draft_forwards", "rounds")}
        out[arm] = dict(ms_per_token=x["wall_ms"] / x["tokens"], drafter_time_share=x["draft_ms"] / x["wall_ms"],
                        ms_per_drafter_call=x["draft_ms"] / max(x["draft_forwards"], 1), ms_per_target_call=x["verify_ms"] / max(x["rounds"], 1),
                        drafter_calls_per_100=100 * x["draft_forwards"] / x["tokens"], target_calls_per_100=100 * x["rounds"] / x["tokens"])
    for arm in out:
        out[arm]["speed_vs_target"] = out[TARGET]["ms_per_token"] / out[arm]["ms_per_token"]
    share = out["fixed32"]["drafter_time_share"]
    return dict(prompts=[r["id"] for r in rows], arms=out, calls_saved_7b=CALLS_SAVED, gain_mimir64_vs_fixed32=1 / (1 - CALLS_SAVED * share))


def lock_forecast(out, rows):
    """Write the forecast once; a resumed run must find the same one."""
    path, text = out/"forecast.json", json.dumps(forecast(rows), indent=1, sort_keys=True) + "\n"
    if path.is_file():
        assert path.read_text() == text, "forecast.json does not follow from the calibration rows"
        return
    assert not list((out/"main").glob("*.json")), "main prompts ran before the forecast was written"
    path.write_text(text)
    record = dict(written_at=strftime("%Y-%m-%d %H:%M:%S %z"), sha256=sha256(text.encode()).hexdigest())
    (out/"forecast_lock.json").write_text(json.dumps(record, indent=1) + "\n")
    print(f"Forecast locked before the main run: {record}", flush=True)


def experiment(out, calib, main, documents, eos, q, p, limit, left=lambda: 1e9):
    from mimir_engine import BIG, Engine

    def build(cfg):
        return Engine(cfg, eos, q.config.vocab_size, documents)
    rows = phase(out, "calib", calib, BIG, build, q, p, eos, limit, left, fatal=True, archive=ARCHIVE)
    if rows is None:
        return False
    lock_forecast(out, rows)
    return phase(out, "main", main, BIG, build, q, p, eos, limit, left, fatal=False, archive=ARCHIVE) is not None


def finite(model, prompts):
    """Whether every logit of whole prompts is finite and a short greedy output is not one token repeated"""
    import torch
    for tokens in prompts:
        ids = torch.tensor([tokens], device=model.device)
        if not torch.isfinite(model(ids, use_cache=False).logits.float()).all():
            return False
    out = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=16, do_sample=False, pad_token_id=0)[0, len(tokens):]
    return len(set(out.tolist())) > 1


def load_target(path, prompts, load):
    """The target in FP16, or in BF16 when FP16 overflows. `load(path, dtype name)` returns the model."""
    for name in ("float16", "bfloat16"):
        model = load(path, name)
        if finite(model, prompts):
            print(f"Target runs in {name}", flush=True)
            return model, name
        print(f"Target gives non-finite or constant output in {name}", flush=True)
        del model
        gc.collect()
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    raise SystemExit("The target gives unusable logits in FP16 and in BF16. Send back the results folder.")


def cached(name, revisions=REVISIONS):
    """Local folder of a completely downloaded model, or None"""
    from huggingface_hub import snapshot_download
    try:
        path = Path(snapshot_download(name, revision=revisions[name], allow_patterns=FILES, local_files_only=True))
    except Exception:       # noqa: BLE001  not in the cache
        return None
    index = path/"model.safetensors.index.json"
    wanted = set(json.loads(index.read_text())["weight_map"].values()) if index.is_file() else {"model.safetensors"}
    return path if (path/"config.json").is_file() and all((path/f).is_file() for f in wanted) else None


class CacheDropper(threading.Thread):
    """While a model loads, let go of its files in the page cache. CPU and GPU share the 128 GB of a GB10: 65 GB of weights plus
    65 GB of cached files do not fit, and dropping all caches needs root, while a user may do it for files of their own."""
    def __init__(self, folder):
        super().__init__(daemon=True)
        self.files, self.stop = [f.resolve() for f in Path(folder).glob("*.safetensors")], threading.Event()

    def drop(self):
        for file in self.files:
            fd = os.open(file, os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)

    def run(self):
        while not self.stop.wait(5):
            self.drop()

    def __enter__(self):
        self.drop()
        self.start()

    def __exit__(self, *error):
        self.stop.set()
        self.join()
        self.drop()


def memory_available_gb():
    """Free memory; on a GB10 the CPU and the GPU share it"""
    try:
        line = next(x for x in Path("/proc/meminfo").read_text().splitlines() if x.startswith("MemAvailable"))
        return int(line.split()[1]) * 1024 / 1e9
    except (OSError, StopIteration):
        return None


def check(out):
    from gb10_driver import gpu_snapshot
    report, problems = dict(machine=platform.machine(), python=sys.version.split()[0], time=strftime("%Y-%m-%d %H:%M:%S")), []
    import torch
    report.update(torch=torch.__version__, cuda=torch.version.cuda)
    if not torch.cuda.is_available():
        problems.append("CUDA không dùng được. Thử `nvidia-smi`; nếu lệnh đó cũng lỗi thì tài khoản chưa có quyền dùng GPU.")
    else:
        report["device"] = torch.cuda.get_device_name(0)
        if "GB10" not in report["device"] and os.environ.get("SWM_ALLOW_ANY_GPU") != "1":
            problems.append(f"Cần GPU NVIDIA GB10, máy này là {report['device']}.")
        x = torch.randn(2048, 2048, device="cuda", dtype=torch.float16)
        report["fp16_ok"] = bool(torch.isfinite((x @ x).float()).all())
        if not report["fp16_ok"]:
            problems.append("Phép nhân ma trận FP16 cho kết quả sai.")
    try:
        from mimir_engine import library
        library()
        report["engine"] = "ok"
    except Exception as error:      # noqa: BLE001
        problems.append(f"Không biên dịch được bộ nhớ C++ ({type(error).__name__}). Máy cần có `g++`.")
    report["models_ready"] = {name: bool(cached(name)) for name in REVISIONS}
    cache = Path(os.environ.get("HF_HOME", Path.home()/".cache/huggingface"))
    cache.mkdir(parents=True, exist_ok=True)
    report["disk_free_gb"] = round(shutil.disk_usage(cache).free / 1e9, 1)
    if not report["models_ready"][BIG_TARGET] and report["disk_free_gb"] < NEED_DISK_GB:
        problems.append(f"Ổ đĩa chứa {cache} chỉ còn {report['disk_free_gb']} GB, cần {NEED_DISK_GB} GB để tải model. Đặt HF_CACHE sang ổ khác.")
    memory = memory_available_gb()
    report["memory_available_gb"] = memory and round(memory, 1)
    if memory is not None and memory < NEED_MEMORY_GB:
        problems.append(f"Bộ nhớ trống {memory:.0f} GB, cần {NEED_MEMORY_GB} GB. Đợi tiến trình khác xong rồi chạy lại.")
    snap = gpu_snapshot({os.getpid()})
    report["other_gpu_processes"], report["problems"] = snap["foreign_gpu_procs"], problems
    (out/"check.json").write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=1, ensure_ascii=False))
    if snap["foreign_gpu_procs"] and not snap["foreign_gpu_procs"].startswith("nvidia-smi failed"):
        print("CẢNH BÁO: có tiến trình khác đang dùng GPU. Vẫn chạy được, nhưng số đo thời gian sẽ nhiễu.")
    print("OK" if not problems else "CÓ VẤN ĐỀ:\n  - " + "\n  - ".join(problems))
    return 1 if problems else 0


def download(revisions=REVISIONS):
    """Each attempt is a new process, so a stuck connection or a changed transfer setting never outlives it."""
    code = ("import sys; from huggingface_hub import snapshot_download; "
            "snapshot_download(sys.argv[1], revision=sys.argv[2], allow_patterns=sys.argv[3].split(','), max_workers=4)")
    for name, revision in revisions.items():
        for attempt in range(1, 31):
            if cached(name, revisions):
                break
            print(f"{strftime('%H:%M:%S')} Tải {name}, lần {attempt}", flush=True)
            env = dict(os.environ, HF_HUB_DOWNLOAD_TIMEOUT="60", **({"HF_HUB_DISABLE_XET": "1"} if attempt % 2 == 0 else {}))
            if subprocess.run([sys.executable, "-c", code, name, revision, ",".join(FILES)], env=env).returncode:
                sleep(min(20 * attempt, 120))
        if not cached(name, revisions):
            print(f"Chưa tải xong {name}. Kiểm tra mạng tới huggingface.co rồi chạy lại cùng lệnh; phần đã tải được giữ lại.")
            return 1
        print(f"Đã có đủ {name}", flush=True)
    return 0


def run(out, revision):
    from dataclasses import asdict
    import torch
    import transformers
    from threadpoolctl import threadpool_limits
    from benchmark_full_eval import RunState, make_infer
    from benchmark_online_corpus import atomic, canonical
    from suffix_lab.runtime import load_model
    import device_profile
    from frontier_e2e_core import Handoff
    from gb10_driver import Monitor, wait_until_idle
    from mimir_engine import BIG, Engine, library, run as decode

    devices = device_profile.check(torch)
    library()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    paths = {name: cached(name) for name in REVISIONS}
    if not all(paths.values()):
        raise SystemExit("Chưa có đủ model: chạy bước download trước.")
    calib, main_prompts, documents, eos = workload()
    wait_until_idle("test 4")
    monitor = Monitor(out/"monitor.csv", os.getpid())
    monitor.start()

    def load(path, name):
        from transformers import AutoModelForCausalLM
        with CacheDropper(path):
            return AutoModelForCausalLM.from_pretrained(path, local_files_only=True, torch_dtype=getattr(torch, name), device_map={"": 0},
                                                        attn_implementation="sdpa").eval()
    started = perf_counter()
    with torch.inference_mode(), threadpool_limits(limits=2):
        q = load_model(paths[DRAFTER], "cuda:0")
        p, dtype = load_target(paths[BIG_TARGET], [t for _, _, t in calib[:4]], load)
        session.NEAR_TIE = NEAR_TIE[dtype]
        manifest = json.loads(canonical(dict(
            protocol="mimir-gb10-32b-v1", revision=revision, models=REVISIONS, limit=LIMIT, calib=[i for i, _, _ in calib],
            main=[i for i, _, _ in main_prompts], arms={TARGET: None, **{a: asdict(c) for a, c in BIG.items()}}, order="Williams",
            store="3,016 texts, outputs of Qwen2.5-7B-Instruct", dtype=dict(drafter="float16", target=dtype), near_tie=NEAR_TIE[dtype],
            attention=[q.config._attn_implementation, p.config._attn_implementation], devices=devices, torch=str(torch.__version__),
            transformers=transformers.__version__, cuda=torch.version.cuda)))
        path = out/"manifest.json"
        if path.is_file() and json.loads(path.read_bytes()) != manifest:
            raise SystemExit("results/ chứa kết quả của phiên bản khác. Đổi tên thư mục results rồi chạy lại.")
        atomic(path, manifest)
        prompt = max((t for _, _, t in calib + main_prompts), key=len)      # untimed warm-up on memories that are thrown away
        make_infer(q, p, eos, 24, RunState(), measure=False)(prompt, None, TARGET)
        for cfg in BIG.values():
            decode(q, p, prompt, Engine(cfg, eos, q.config.vocab_size, documents[:16]), eos, 24, Handoff(mode=cfg.stop))
        print(f"Ready after {(perf_counter()-started)/60:.1f} min", flush=True)
        finished = experiment(out, calib, main_prompts, documents, eos, q, p, LIMIT)
    monitor.stop.set()
    monitor.join(timeout=60)
    atomic(out/"status.json", dict(finished=finished))
    from mimir_score4 import write
    try:
        write(out, out)
    except Exception as error:      # noqa: BLE001  the raw rows are what matters
        print(f"Scoring failed ({type(error).__name__}: {error}); the raw results are packed and can be scored later.", flush=True)
    pack(out, ARCHIVE)
    print(f"XONG. Gửi lại file: {out/ARCHIVE}", flush=True)


def status(out):
    for name, total in (("calib", 2 * CALIB), ("main", 2 * MAIN)):
        files = sorted((out/name).glob("*.json"))
        line = f"{name}: {len(files)}/{total} câu"
        if files and len(files) < total:
            spent = [b - a for a, b in (json.loads(f.read_bytes())["clock"] for f in files)]
            line += f", {sum(spent)/len(spent):.0f} giây mỗi câu, còn khoảng {(total - len(files)) * sum(spent) / len(spent) / 3600:.1f} giờ"
        print(line)
    done = (out/"status.json").is_file() and (out/ARCHIVE).is_file()
    print(f"ĐÃ XONG. Gửi lại file: {out/ARCHIVE}" if done else "Chưa xong.")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("check", "download", "run", "status"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--revision", default="")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.stage == "run":
        if not args.revision:
            parser.error("run needs --revision")
        return run(args.output, args.revision)
    return download() if args.stage == "download" else dict(check=check, status=status)[args.stage](args.output)


if __name__ == "__main__":
    sys.exit(main())
