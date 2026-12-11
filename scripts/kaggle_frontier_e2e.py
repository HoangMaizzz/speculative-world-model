"""Launch the frontier E2E benchmark with the pinned Kaggle environment."""

import argparse
import os
from pathlib import Path
import re
import subprocess

from benchmark_frontier_e2e import ARCHIVE, load_data
from kaggle_extension_cell import run_streamed
from kaggle_single_cell import check_gpus, child_environment, ensure_environment, setup_command


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--per-domain", type=int, default=30, choices=range(1, 31))
    parser.add_argument("--max-new", type=int, default=256, choices=range(1, 257))
    study = parser.add_mutually_exclusive_group()
    study.add_argument("--arms", nargs="+")
    study.add_argument("--preset", choices=("verifier-budget", "call-bound"))
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    revision = args.revision
    if not re.fullmatch("[a-f0-9]{40}", revision):
        parser.error("Expected a full Git commit SHA")
    if (repo/".git").exists():
        actual = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, cwd=repo).strip()
    else:
        actual = (repo/"REVISION.txt").read_text(encoding="ascii").strip()
    if actual != revision:
        raise ValueError("Source revision does not match the requested commit")
    load_data(args.input)
    if args.resume and not args.resume.is_file():
        raise FileNotFoundError(args.resume)
    check_gpus()
    label = (args.preset or "frontier-e2e").replace("-", "_")
    out = Path("/kaggle/working") / f"{label}_{args.per_domain}x2_{args.max_new}_{revision[:10]}"
    out.mkdir(parents=True, exist_ok=True)
    venv = Path("/tmp/frontier-e2e-venv")
    log = out/"setup.log"
    python = ensure_environment(venv, log)
    marker = venv/"installed-revision"
    if not marker.is_file() or marker.read_text() != revision:
        setup_command([str(python), "-m", "pip", "install", "torch==2.9.0", "--index-url",
                       "https://download.pytorch.org/whl/cu126"], log)
        setup_command([str(python), "-m", "pip", "install", "-r", str(repo/"requirements-kaggle.txt")], log)
        setup_command([str(python), "-m", "pip", "install", "--no-deps", "-e", str(repo)], log)
        marker.write_text(revision)
    env = child_environment(os.environ)
    env.setdefault("HF_HOME", "/tmp/frontier-e2e-hf")
    env["OMP_NUM_THREADS"] = "2"
    command = [str(python), "-u", str(repo/"scripts/benchmark_frontier_e2e.py"), "--input", args.input,
               "--output", str(out), "--revision", revision, "--per-domain", str(args.per_domain),
               "--max-new", str(args.max_new)]
    if args.arms:
        command.extend(("--arms", *args.arms))
    if args.preset:
        command.extend(("--preset", args.preset))
    if args.resume:
        command.extend(("--resume", str(args.resume)))
    code = run_streamed(command, cwd=repo, env=env, log_path=out/"run.log")
    if code:
        raise SystemExit(code)
    print(out/ARCHIVE, flush=True)


if __name__ == "__main__":
    main()
