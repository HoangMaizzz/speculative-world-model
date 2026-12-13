"""Kaggle launcher for the memory-scaling corpus (G1: GSM8K + MATH train, G1b: MBPP), T4 x2.

Sets up the pinned environment and runs scripts/memory_corpus.py. Exit code 3 from the generator means the time
budget ran out: save memory_corpus.zip, then rerun the cell with RESUME set to it.
"""

import argparse
import os
from pathlib import Path
import re
import subprocess
from time import perf_counter

from kaggle_extension_cell import run_streamed
from kaggle_single_cell import check_gpus, child_environment, ensure_environment, setup_command


def main():
    started = perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--hours", type=float, default=9.0)
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--no-mbpp", action="store_true")
    parser.add_argument("--family", choices=("qwen", "llama"), default="qwen")
    parser.add_argument("--workload", choices=("math", "code"), default="math")
    parser.add_argument("--seed-input", help="pinned Qwen seed data (needed by a math bundle)")
    parser.add_argument("--output-root", type=Path, default=Path("/kaggle/working"))
    args = parser.parse_args()
    if not re.fullmatch("[a-f0-9]{40}", args.revision):
        parser.error("Expected a full Git commit SHA")
    repo = Path(__file__).resolve().parents[1]
    actual = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, cwd=repo).strip()
    if actual != args.revision:
        raise ValueError("Source revision does not match the requested commit")
    if args.resume and not args.resume.is_file():
        raise FileNotFoundError(args.resume)
    check_gpus()
    setting = "" if (args.family, args.workload) == ("qwen", "math") else f"{args.family}_{args.workload}_"
    out = args.output_root / f"memory_corpus_{setting}{'smoke' if args.smoke else 'full'}_{args.revision[:10]}"
    out.mkdir(parents=True, exist_ok=True)
    venv = Path("/tmp/frontier-e2e-venv")
    log = out/"setup.log"
    python = ensure_environment(venv, log)
    marker = venv/"installed-revision"
    if not marker.is_file() or marker.read_text() != args.revision:
        setup_command([str(python), "-m", "pip", "install", "torch==2.9.0", "--index-url",
                       "https://download.pytorch.org/whl/cu126"], log)
        setup_command([str(python), "-m", "pip", "install", "-r", str(repo/"requirements-kaggle.txt")], log)
        setup_command([str(python), "-m", "pip", "install", "--no-deps", "-e", str(repo)], log)
        marker.write_text(args.revision)
    env = child_environment(os.environ)
    env.setdefault("HF_HOME", "/tmp/memory-corpus-hf")
    env["OMP_NUM_THREADS"] = "2"
    env["PATH"] = os.pathsep.join((str(python.parent), env.get("PATH", "")))
    remaining = args.hours - (perf_counter() - started) / 3600
    if remaining <= 0:
        raise RuntimeError("Session budget elapsed during environment setup")
    command = [str(python), "-u", str(repo/"scripts/memory_corpus.py"), "--output", str(out/"corpus"),
               "--revision", args.revision, "--hours", str(remaining), "--batch", str(args.batch)]
    if args.resume:
        command += ["--resume", str(args.resume)]
    if args.smoke:
        command.append("--smoke")
    if args.no_mbpp:
        command.append("--no-mbpp")
    command += ["--family", args.family, "--workload", args.workload]
    if args.seed_input:
        command += ["--seed-input", args.seed_input]
    code = run_streamed(command, cwd=repo, env=env, log_path=out/"corpus.log")
    if code not in (0, 3):
        raise SystemExit(code)
    print(out/"corpus"/"memory_corpus.zip", flush=True)
    if code == 3:
        print("Paused before all prompts finished: save the ZIP, then rerun with RESUME set to it.", flush=True)


if __name__ == "__main__":
    main()
