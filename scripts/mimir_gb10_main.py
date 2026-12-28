"""MimirDraft against the strongest published methods on one NVIDIA GB10 (item 2 of the script of 28/12/2026).

  part A   Qwen2.5-1.5B -> 7B, the 300 holdout prompts, one store of 6,032 math and code texts
           target, SuffixDecoding + the same store, tuned fixed policy 64, MimirDraft 64
  part B   Llama-3.2-1B -> 3.1-8B, the 200 math prompts of session 10, store of 3,016 texts
           the same four, Token Recycling and DFlash (dflash_baseline.py)

  check      GPU, compiler, memory, disk, access to the models; no model is loaded
  download   the models of the chosen parts at pinned revisions (about 40 GB for both)
  run        per part: 10 prompts spread over the set on throw-away memories (trial), then every prompt; ends with the results ZIP
  status     progress and time left

Our two policies use the cost stop rule and hedge nodes of the speed table (mimir_engine.OLD_RULE). FP16, greedy, up to 256 new tokens,
all arms of a prompt in a Williams order, the whole request timed. DFlash's drafter runs in BF16, its published format.
A failed trial stops the part before the long run. Everything resumes at the first unfinished prompt: run the same command again.
Predictions: docs/MEMORY_E2E_PREDICTIONS.vi.md, P169-P177. Scoring: mimir_score6.py."""

import argparse
import gzip
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from time import perf_counter, strftime

import mimir_gb10 as G
from dflash_baseline import ARM as DFLASH, REPO as DFLASH_REPO
from mimir_session import LIMIT, NEAR_TIE, TARGET, gaps, pack, phase
from mimir_session5 import Public, configs, public_arms, seeds, workload as from_archives

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = "gb10_main_results.zip"
INPUTS = ROOT/"inputs"           # in the package only: the two workloads, written by gb10/build_main_package.py
PARTS = dict(A="holdout_gb10", B="llama_gb10")
FAMILY = dict(A="qwen", B="llama")
TOTAL = dict(A=300, B=200)
DFLASH_REVISION = "d3af30def9601abdd10810aba220d692f0e803f0"
SIZE_GB = {"Qwen/Qwen2.5-1.5B-Instruct": 3.1, "Qwen/Qwen2.5-7B-Instruct": 15.3, "meta-llama/Llama-3.2-1B-Instruct": 2.5,
           "meta-llama/Llama-3.1-8B-Instruct": 16.1, DFLASH_REPO: 2.1}
NEED_MEMORY_GB, TRIAL = 45, 10
SHORTEST_BLOCK = 2.5        # DFlash commits 4.3 tokens per target call on GSM8K in its paper; far less means a wrong set-up


def workload(part):
    """prompts [(id, dataset, tokens)], store texts, EOS ids, model revisions"""
    file = INPUTS/f"{part}.json.gz"
    if not file.is_file():
        return from_archives(PARTS[part])
    x = json.loads(gzip.decompress(file.read_bytes()))
    return [tuple(p) for p in x["prompts"]], x["documents"], set(x["eos"]), x["models"]


def freeze(part):
    """The bytes of INPUTS/<part>.json.gz"""
    prompts, documents, eos, models = from_archives(PARTS[part])
    return gzip.compress(json.dumps(dict(prompts=prompts, documents=documents, eos=sorted(eos), models=models), separators=(",", ":")).encode(), mtime=0)


def revisions(part):
    from model_families import FAMILIES
    models, family = workload(part)[3], FAMILIES[FAMILY[part]]
    out = {family["drafter"]: models[family["drafter"]], family["target"]: models[family["target"]]}
    return out | ({DFLASH_REPO: DFLASH_REVISION} if part == "B" else {})


def spread(prompts, count=TRIAL):
    """`count` prompts, as even as possible over the datasets and over the order"""
    groups = {}
    for i, (_, dataset, _) in enumerate(prompts):
        groups.setdefault(dataset, []).append(i)
    picked = []
    for k, places in enumerate(groups.values()):
        n = min(count // len(groups) + (k < count % len(groups)), len(places))
        picked += [places[(2 * j + 1) * len(places) // (2 * n)] for j in range(n)]
    return [prompts[i] for i in sorted(picked)]


def machine():
    """What the timing depends on besides the code"""
    def first(command):
        try:
            return subprocess.run(command, capture_output=True, text=True, timeout=20).stdout.strip().splitlines()[0]
        except (OSError, IndexError, subprocess.SubprocessError):
            return None
    try:
        cpu = sorted({x.split(":", 1)[1].strip() for x in Path("/proc/cpuinfo").read_text().splitlines() if x.startswith(("model name", "CPU part"))})
    except OSError:
        cpu = []
    return dict(gpu=first(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"]), driver=first(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]),
                cpu=cpu, cores=os.cpu_count(), machine=platform.machine(), system=platform.release(), python=sys.version.split()[0])


def check(out, parts):
    from gb10_driver import gpu_snapshot
    report, problems = dict(parts=parts, time=strftime("%Y-%m-%d %H:%M:%S"), machine=machine()), []
    import torch
    report.update(torch=torch.__version__, cuda=torch.version.cuda)
    if not torch.cuda.is_available():
        problems.append("CUDA không dùng được. Thử `nvidia-smi`; nếu lệnh đó cũng lỗi thì tài khoản chưa có quyền dùng GPU.")
    else:
        report["device"] = torch.cuda.get_device_name(0)
        if "GB10" not in report["device"] and os.environ.get("SWM_ALLOW_ANY_GPU") != "1":
            problems.append(f"Cần GPU NVIDIA GB10, máy này là {report['device']}.")
        for name in ("float16", "bfloat16"):
            x = torch.randn(2048, 2048, device="cuda", dtype=getattr(torch, name))
            if not torch.isfinite((x @ x).float()).all():
                problems.append(f"Phép nhân ma trận {name} cho kết quả sai.")
    try:
        from mimir_engine import library
        library()
        import tempfile
        import build_suffix_decoding
        build_suffix_decoding.load(Path(tempfile.gettempdir())/"mimir_suffix_build")
        report["engines"] = "ok"
    except Exception as error:      # noqa: BLE001
        problems.append(f"Không biên dịch được mã C++ ({type(error).__name__}: {str(error)[:200]}). Máy cần có `g++`.")
    missing = {}
    for part in parts:
        pinned = revisions(part)
        missing |= {name: rev for name, rev in pinned.items() if not G.cached(name, pinned)}
    report["models_missing"] = sorted(missing)
    gated = [name for name in missing if name.startswith("meta-llama/")]
    if gated:
        from huggingface_hub import hf_hub_download
        for name in gated:
            try:
                hf_hub_download(name, "config.json", revision=missing[name])
            except Exception as error:      # noqa: BLE001
                problems.append(f"Chưa tải được {name} ({type(error).__name__}). Phần B cần token Hugging Face có quyền đọc model này (mục 2 của hướng dẫn), "
                                "hoặc chạy riêng phần A bằng PARTS=A.")
                break
    cache = Path(os.environ.get("HF_HOME", Path.home()/".cache/huggingface"))
    cache.mkdir(parents=True, exist_ok=True)
    free, need = shutil.disk_usage(cache).free / 1e9, sum(SIZE_GB[n] for n in missing) + 3
    report["disk_free_gb"] = round(free, 1)
    if missing and free < need:
        problems.append(f"Ổ đĩa chứa {cache} chỉ còn {free:.0f} GB, cần {need:.0f} GB để tải model. Đặt HF_CACHE sang ổ khác.")
    memory = G.memory_available_gb()
    report["memory_available_gb"] = memory and round(memory, 1)
    if memory is not None and memory < NEED_MEMORY_GB:
        problems.append(f"Bộ nhớ trống {memory:.0f} GB, cần {NEED_MEMORY_GB} GB. Đợi tiến trình khác xong rồi chạy lại.")
    snap = gpu_snapshot({os.getpid()})
    report["other_gpu_processes"], report["problems"] = snap["foreign_gpu_procs"], problems
    (out/"check.json").write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=1, ensure_ascii=False))
    if snap["foreign_gpu_procs"] and not snap["foreign_gpu_procs"].startswith("nvidia-smi failed"):
        print("CẢNH BÁO: có tiến trình khác đang dùng GPU. Nên đợi nó xong: bài này đo tốc độ, chạy chung thì số bị nhiễu.")
    print("OK" if not problems else "CÓ VẤN ĐỀ:\n  - " + "\n  - ".join(problems))
    return 1 if problems else 0


def published(setting, documents, vocab, suffix_build, dflash=None):
    """The published arms with fresh state. `dflash`: function of the prompt, for the part that has DFlash"""
    public = Public(public_arms(setting), documents, seeds(setting), vocab, suffix_build)
    if dflash:
        public.arms, public.others = (*public.arms, DFLASH), {DFLASH: dflash}
    return public


def trial_report(rows, prompts):
    """Tree sizes and learning are checked by mimir_session.check; here every output, DFlash's acceptance and the time ahead."""
    wrong = [g for g in gaps(rows) if g[2] > NEAR_TIE]
    if wrong:
        raise SystemExit(f"Output khác target ở chỗ không phải hòa điểm: {wrong}. Dừng để kiểm lại; hãy gửi lại thư mục results.")
    if DFLASH in rows[0]["runs"]:
        runs = [r["runs"][DFLASH] for r in rows]
        block = sum(len(x["tokens"]) for x in runs) / max(sum(x["counts"]["rounds"] for x in runs), 1)
        if block < SHORTEST_BLOCK:
            raise SystemExit(f"DFlash chỉ sinh {block:.2f} token mỗi lượt target, thấp bất thường (bài gốc: khoảng 4,3). Dừng để kiểm lại; hãy gửi lại thư mục results.")
        print(f"DFlash: {block:.2f} token mỗi lượt target", flush=True)
    speed = {a: round(1000 * sum(len(r["runs"][a]["tokens"]) for r in rows) / sum(r["runs"][a]["counts"]["wall_ms"] for r in rows), 1) for a in rows[0]["runs"]}
    hours = sum(b - a for a, b in (r["clock"] for r in rows)) / len(rows) * prompts / 3600
    print(f"Chạy thử {len(rows)} câu đạt. token/giây: {speed}. Phần chính {prompts} câu ước tính {hours:.1f} giờ.", flush=True)


def experiment(out, setting, prompts, documents, eos, q, p, limit, suffix_build, dflash=None, left=lambda: 1e9, trial=TRIAL):
    from mimir_engine import Engine
    ours, vocab = configs(setting), p.config.vocab_size

    def build(cfg):
        return Engine(cfg, eos, q.config.vocab_size, documents)
    archive = f"{setting}.zip"
    rows = phase(out, "trial", spread(prompts, trial), ours, build, q, p, eos, limit, left, archive=archive, fatal=True,
                 public=published(setting, documents, vocab, suffix_build, dflash))
    if rows is None:
        return False
    trial_report(rows, len(prompts))
    return phase(out, setting, prompts, ours, build, q, p, eos, limit, left, archive=archive, fatal=False,
                 public=published(setting, documents, vocab, suffix_build, dflash)) is not None


def run(root, part, revision):
    from dataclasses import asdict
    import tempfile
    import torch
    import transformers
    from threadpoolctl import threadpool_limits
    from benchmark_full_eval import make_infer
    from benchmark_online_corpus import atomic, canonical
    from suffix_lab.runtime import load_model, load_target
    import device_profile
    import dflash_baseline
    from frontier_e2e_core import Handoff
    from gb10_driver import Monitor, wait_until_idle
    from mimir_engine import Engine, library, run as decode

    setting, out = PARTS[part], root/part
    out.mkdir(parents=True, exist_ok=True)
    if (out/"status.json").is_file() and json.loads((out/"status.json").read_text())["finished"]:
        print(f"Phần {part} đã xong từ trước.", flush=True)
        return
    devices = device_profile.check(torch)
    library()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    pinned, suffix_build = revisions(part), Path(tempfile.gettempdir())/"mimir_suffix_build"
    paths = {name: G.cached(name, pinned) for name in pinned}
    if not all(paths.values()):
        raise SystemExit("Chưa có đủ model: chạy bước download trước.")
    prompts, documents, eos, _ = workload(part)
    drafter, target = list(pinned)[:2]
    wait_until_idle(f"phần {part}")
    monitor = Monitor(out/"monitor.csv", os.getpid())
    monitor.start()
    started = perf_counter()
    with torch.inference_mode(), threadpool_limits(limits=2):
        q = load_model(paths[drafter], "cuda:0")
        p, _, _ = load_target(paths[target], dict(target_precision="fp16", target_gpu0_layers=None, exclude_inter_gpu_transfer_time=False, single_device=True))
        dflash = None
        if part == "B":
            d = dflash_baseline.load(paths[DFLASH_REPO], "cuda:0")

            def dflash(prompt, limit=LIMIT):
                return dflash_baseline.generate(d, p, prompt, eos, limit)
        manifest = json.loads(canonical(dict(
            protocol="mimir-gb10-main-v1", part=part, setting=setting, revision=revision, models=pinned, limit=LIMIT, prompts=[i for i, _, _ in prompts],
            trial=[i for i, _, _ in spread(prompts)], arms={TARGET: None, **dict.fromkeys(public_arms(setting)), **({DFLASH: dict(block=d.block, dtype="bfloat16")} if dflash else {}),
                                                         **{a: asdict(c) for a, c in configs(setting).items()}},
            order="Williams", attention=[q.config._attn_implementation, p.config._attn_implementation], devices=devices, torch=str(torch.__version__),
            transformers=transformers.__version__, cuda=torch.version.cuda, dtype="float16")))
        path = out/"manifest.json"
        if path.is_file():
            old = json.loads(path.read_bytes())
            old.pop("machine", None)
            if old != manifest:
                raise SystemExit("results/ chứa kết quả của phiên bản khác. Đổi tên thư mục results rồi chạy lại.")
        atomic(path, manifest | dict(machine=machine()))
        prompt = max((t for _, _, t in prompts), key=len)      # untimed warm-up of every arm on memories that are thrown away
        warm = published(setting, documents[:seeds(setting) + 8], p.config.vocab_size, suffix_build)
        infer = make_infer(q, p, eos, 24, warm.state, measure=False, rest_mem=warm.rest)
        for arm in (TARGET, *warm.arms):
            infer(prompt, None, arm)
        if dflash:
            dflash(prompt, 24)
        for cfg in configs(setting).values():
            decode(q, p, prompt, Engine(cfg, eos, q.config.vocab_size, documents[:16]), eos, 24, Handoff(mode=cfg.stop))
        print(f"Phần {part}: sẵn sàng sau {(perf_counter()-started)/60:.1f} phút", flush=True)
        finished = experiment(out, setting, prompts, documents, eos, q, p, LIMIT, suffix_build, dflash)
    monitor.stop.set()
    monitor.join(timeout=60)
    atomic(out/"status.json", dict(finished=finished))
    finish(root)


def finish(root):
    """Score the finished prompts of both parts and pack everything into the file to send back"""
    folders = [root/part for part, setting in PARTS.items() if list((root/part/setting).glob("*.json"))]
    if folders and subprocess.run([sys.executable, "-u", str(ROOT/"scripts/mimir_score6.py"), *map(str, folders), "--out", str(root)]).returncode:
        print("Chấm điểm lỗi; dữ liệu thô vẫn được đóng gói và có thể chấm lại sau.", flush=True)
    pack(root, ARCHIVE)
    print(f"Đã đóng gói: {root/ARCHIVE}", flush=True)


def status(root, parts):
    for part in parts:
        for name, title, total in (("trial", "chạy thử", TRIAL), (PARTS[part], "chính", TOTAL[part])):
            files = sorted((root/part/name).glob("*.json"))
            line = f"Phần {part}, {title}: {len(files)}/{total} câu"
            if files and len(files) < total:
                spent = [b - a for a, b in (json.loads(f.read_bytes())["clock"] for f in files)]
                line += f", {sum(spent)/len(spent):.0f} giây mỗi câu, còn khoảng {(total - len(files)) * sum(spent) / len(spent) / 3600:.1f} giờ"
            print(line)
    done = [p for p in parts if (root/p/"status.json").is_file() and json.loads((root/p/"status.json").read_text())["finished"]]
    if done == list(parts) and (root/ARCHIVE).is_file():
        print(f"ĐÃ XONG. Gửi lại file: {root/ARCHIVE}")
    else:
        print("Chưa xong." + (f" Đã xong phần: {', '.join(done)}." if done else ""))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("check", "download", "run", "status"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--parts", default="AB", type=lambda x: [p for p in PARTS if p in x.upper()])
    parser.add_argument("--revision", default="")
    args = parser.parse_args()
    if not args.parts:
        parser.error("--parts is A, B or AB")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.stage == "check":
        return check(args.output, args.parts)
    if args.stage == "download":
        return next((1 for part in args.parts if G.download(revisions(part))), 0)
    if args.stage == "status":
        return status(args.output, args.parts)
    if not args.revision or len(args.parts) != 1:
        parser.error("run needs --revision and one part")
    return run(args.output, args.parts[0], args.revision)


if __name__ == "__main__":
    sys.exit(main())
