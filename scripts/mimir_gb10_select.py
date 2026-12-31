"""MimirDraft with selection on one NVIDIA GB10: scenario 10 and scenario 12 of the script of 31/12/2026 (10th version).

  part A   package G   Qwen2.5-1.5B -> 7B, the 300 holdout prompts, one store of 6,032 texts: the target, SuffixDecoding + the same store, Token
                       Recycling and nine decoders of ours (mimir_packs.ARMS["G"])
  part B   package H   Llama-3.2-1B -> 3.1-8B, 200 math prompts: the same twelve and DFlash
  part C   package N   scenario 12 as in Kaggle session 17, N1-N10, on the prompts of part A. The target does not run again: outputs are compared with
                       those of part A, so part A comes first

  check      GPU, compiler, memory, disk, access to the models; no model is loaded
  download   the models of the chosen parts at pinned revisions (about 40 GB for all)
  run        per part: constants of the stop rule on 20 prompts outside the evaluation, 10 prompts spread over the set on throw-away memories
             (trial), then every prompt; ends with the results ZIP
  status     progress and time left

FP16, greedy, up to 256 new tokens, all arms of a prompt in a Williams order, the whole request timed. DFlash's drafter runs in BF16, its published
format. A failed trial stops the part before the long run. Everything resumes at the first unfinished prompt: run the same command again.
Predictions: docs/MEMORY_E2E_PREDICTIONS.vi.md, P263-P278. Scoring: mimir_score11.py."""

import argparse
from dataclasses import asdict
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import mimir_gb10 as G
import mimir_gb10_main as B
from machine_info import machine
import mimir_packs as K
from mimir_session import LIMIT, TARGET, pack, phase

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = "gb10_select_results.zip"
INPUTS = ROOT/"inputs"           # in the package only, written by gb10/build_select_package.py
PARTS = dict(A="G", B="H", C="N")
TOTAL = dict(A=300, B=200, C=300)
DFLASH = B.DFLASH
NEED_MEMORY_GB = 70


def workload(part):
    """prompts, prompts outside the evaluation, the store they are decoded with, the store, EOS ids, model revisions"""
    name = "H" if part == "B" else "G"
    file = INPUTS/f"{name}.json.gz"
    if not file.is_file():
        prompts, outside, store, documents, _, eos, models = K.workload(name)
        return prompts, outside, store, documents, eos, models
    x = json.loads(gzip.decompress(file.read_bytes()))
    left_out = set(x["left_out"])
    return ([tuple(p) for p in x["prompts"]], [tuple(p) for p in x["outside"]], [d for i, d in enumerate(x["documents"]) if i not in left_out], x["documents"], set(x["eos"]), x["models"])


def freeze(name):
    """The bytes of INPUTS/<name>.json.gz"""
    prompts, outside, store, documents, _, eos, models = K.workload(name)
    kept = {tuple(d) for d in store}
    x = dict(prompts=prompts, outside=outside, documents=documents, left_out=[i for i, d in enumerate(documents) if tuple(d) not in kept], eos=sorted(eos), models=models)
    return gzip.compress(json.dumps(x, separators=(",", ":")).encode(), mtime=0)


def revisions(part):
    from model_families import FAMILIES
    models, family = workload(part)[-1], FAMILIES["llama" if part == "B" else "qwen"]
    out = {family["drafter"]: models[family["drafter"]], family["target"]: models[family["target"]]}
    return out | ({B.DFLASH_REPO: B.DFLASH_REVISION} if part == "B" else {})


def published(name, documents, vocab, suffix_build, dflash=None):
    """the published arms with fresh state, or None for part C"""
    from mimir_session5 import Public, seeds
    if name not in K.PUBLIC:
        return None
    public = Public(K.PUBLIC[name], documents, seeds("llama" if name == "H" else "holdout"), vocab, suffix_build)
    if dflash:
        public.arms, public.others = (*public.arms, DFLASH), {DFLASH: dflash}
    return public


def targets_of_part_a(root):
    rows = [json.loads(f.read_bytes()) for f in sorted((root/"G").glob("*.json"))]
    if len(rows) != TOTAL["A"]:
        raise SystemExit(f"Phần C cần kết quả đầy đủ của phần A ({len(rows)}/{TOTAL['A']} câu). Chạy phần A trước: PARTS=AC.")
    return {r["id"]: r["runs"][TARGET]["tokens"] for r in rows}


def experiment(out, name, prompts, documents, eos, q, p, costs, limit=LIMIT, suffix_build=None, dflash=None, targets=None, left=lambda: 1e9, trial=B.TRIAL):
    def go(folder, prompts, fatal):
        return phase(out, folder, prompts, K.arms(name), lambda cfg: K.make(cfg, eos, q.config.vocab_size, documents), q, p, eos, limit, left, archive=ARCHIVE, fatal=fatal, targets=targets, base_arm=None,
                     public=published(name, documents, p.config.vocab_size, suffix_build, dflash), same_drafts=K.SAME[name], rule=lambda cfg: K.stop_rule(cfg, costs))
    rows = go(f"trial_{name}", B.spread(prompts, trial), True)
    if rows is None:
        return False
    B.trial_report(rows, len(prompts))
    return go(name, prompts, False) is not None


def run(root, part, revision):
    import tempfile
    import torch
    import transformers
    from threadpoolctl import threadpool_limits
    from benchmark_full_eval import RunState, make_infer
    from benchmark_online_corpus import atomic, canonical
    from suffix_lab.runtime import load_model, load_target
    import device_profile
    import dflash_baseline
    from gb10_driver import Monitor, wait_until_idle
    from mimir_engine import library, run as decode

    name, state = PARTS[part], root/f"status_{PARTS[part]}.json"
    if state.is_file() and json.loads(state.read_text())["finished"]:
        print(f"Phần {part} đã xong từ trước.", flush=True)
        return
    targets = targets_of_part_a(root) if part == "C" else None
    devices = device_profile.check(torch)
    library()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    pinned, suffix_build = revisions(part), Path(tempfile.gettempdir())/"mimir_suffix_build"
    paths = {n: G.cached(n, pinned) for n in pinned}
    if not all(paths.values()):
        raise SystemExit("Chưa có đủ model: chạy bước download trước.")
    prompts, outside, store, documents, eos, _ = workload(part)
    drafter, target = list(pinned)[:2]
    wait_until_idle(f"phần {part}")
    monitor = Monitor(root/f"monitor_{name}.csv", os.getpid())
    monitor.start()
    started = perf_counter()
    with torch.inference_mode(), threadpool_limits(limits=2):
        q = load_model(paths[drafter], "cuda:0")
        p, _, _ = load_target(paths[target], dict(target_precision="fp16", target_gpu0_layers=None, exclude_inter_gpu_transfer_time=False, single_device=True))
        dflash = None
        if part == "B":
            d = dflash_baseline.load(paths[B.DFLASH_REPO], "cuda:0")

            def dflash(prompt, limit=LIMIT):
                return dflash_baseline.generate(d, p, prompt, eos, limit)
        manifest = json.loads(canonical(dict(
            protocol="mimir-gb10-select-v1", part=part, pack=name, revision=revision, models=pinned, limit=LIMIT, targets=TARGET if targets is None else "G", prompts=[i for i, _, _ in prompts],
            trial=[i for i, _, _ in B.spread(prompts)], calibration=[i for i, _, _ in outside[:K.CALIBRATION]],
            arms={**({TARGET: None} if targets is None else {}), **dict.fromkeys(K.PUBLIC.get(name, ())), **({DFLASH: dict(block=d.block, dtype="bfloat16")} if dflash else {}), **{a: asdict(c) for a, c in K.ARMS[name].items()}},
            draw_seed=1, noise_seed=1, order="Williams", attention=[q.config._attn_implementation, p.config._attn_implementation], devices=devices, torch=str(torch.__version__),
            transformers=transformers.__version__, cuda=torch.version.cuda, dtype="float16")))
        path = root/f"manifest_{name}.json"
        if path.is_file() and {k: v for k, v in json.loads(path.read_bytes()).items() if k not in ("machine", "costs")} != manifest:
            raise SystemExit("results/ chứa kết quả của phiên bản khác. Đổi tên thư mục results rồi chạy lại.")

        def note(**more):
            atomic(path, manifest | dict(machine=machine()) | more)
            atomic(root/"manifest.json", dict(packs={n: json.loads((root/f"manifest_{n}.json").read_bytes()) for n in PARTS.values() if (root/f"manifest_{n}.json").is_file()}))
        note()
        prompt = max((t for _, _, t in prompts), key=len)      # untimed warm-up of every arm on memories that are thrown away
        warm = published(name, documents[:40], p.config.vocab_size, suffix_build)
        infer = make_infer(q, p, eos, 24, warm.state if warm else RunState(), measure=False, rest_mem=warm.rest if warm else None)
        for arm in (TARGET, *(warm.arms if warm else ())):
            infer(prompt, None, arm)
        if dflash:
            dflash(prompt, 24)
        guess = dict.fromkeys(K.CONSTANTS, dict(q_ms=23., rate=.05, p_ms=76.))
        for cfg in K.ARMS[name].values():
            decode(q, p, prompt, K.make(cfg, eos, q.config.vocab_size, documents[:16]), eos, 24, K.stop_rule(cfg, guess))
        costs = K.calibrate(root, name, outside[:K.CALIBRATION], store, (), eos, q, p, LIMIT)
        note(costs={k: {x: y for x, y in v.items() if x != "log"} for k, v in costs.items()})
        if part == "C":
            K.same_whatever_is_drawn(root, outside[K.CALIBRATION:K.CALIBRATION + K.SEEDED], documents, eos, q, p, LIMIT, costs)
        print(f"Phần {part}: sẵn sàng sau {(perf_counter()-started)/60:.1f} phút", flush=True)
        finished = experiment(root, name, prompts, documents, eos, q, p, costs, LIMIT, suffix_build, dflash, targets)
        if finished and part != "B":
            K.texts(root, name, paths[target])
    monitor.stop.set()
    monitor.join(timeout=60)
    atomic(state, dict(finished=finished))
    finish(root)


def finish(root):
    """Score the finished prompts of every part and pack everything into the file to send back. Answers are graded later, elsewhere: that runs
    programs which the models wrote, and this machine belongs to someone else."""
    if any((root/n).is_dir() for n in PARTS.values()) and subprocess.run([sys.executable, "-u", str(ROOT/"scripts/mimir_score11.py"), str(root), "--out", str(root), "--no-answers"]).returncode:
        print("Chấm điểm lỗi; dữ liệu thô vẫn được đóng gói và có thể chấm lại sau.", flush=True)
    pack(root, ARCHIVE)
    print(f"Đã đóng gói: {root/ARCHIVE}", flush=True)


def status(root, parts):
    done = []
    for part in parts:
        for folder, title, total in ((f"trial_{PARTS[part]}", "chạy thử", B.TRIAL), (PARTS[part], "chính", TOTAL[part])):
            files = sorted((root/folder).glob("*.json"))
            line = f"Phần {part}, {title}: {len(files)}/{total} câu"
            if files and len(files) < total:
                spent = [b - a for a, b in (json.loads(f.read_bytes())["clock"] for f in files)]
                line += f", {sum(spent)/len(spent):.0f} giây mỗi câu, còn khoảng {(total - len(files)) * sum(spent) / len(spent) / 3600:.1f} giờ"
            print(line)
        file = root/f"status_{PARTS[part]}.json"
        done += [part] if file.is_file() and json.loads(file.read_text())["finished"] else []
    if done == list(parts) and (root/ARCHIVE).is_file():
        print(f"ĐÃ XONG. Gửi lại file: {root/ARCHIVE}")
    else:
        print("Chưa xong." + (f" Đã xong phần: {', '.join(done)}." if done else ""))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("check", "download", "run", "status"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--parts", default="ABC", type=lambda x: [p for p in PARTS if p in x.upper()])
    parser.add_argument("--revision", default="")
    args = parser.parse_args()
    if not args.parts:
        parser.error("--parts is A, B, C or several of them")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.stage == "check":
        return B.check(args.output, args.parts, revisions, NEED_MEMORY_GB)
    if args.stage == "download":
        return next((1 for part in args.parts if G.download(revisions(part))), 0)
    if args.stage == "status":
        return status(args.output, args.parts)
    if not args.revision or len(args.parts) != 1:
        parser.error("run needs --revision and one part")
    return run(args.output, args.parts[0], args.revision)


if __name__ == "__main__":
    sys.exit(main())
