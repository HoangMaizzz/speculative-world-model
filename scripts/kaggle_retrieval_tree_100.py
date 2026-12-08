"""Install the pinned T4 runtime and launch the training-free tree experiment."""

import argparse
import os
from pathlib import Path
import re
import subprocess

from benchmark_retrieval_tree_100 import ARCHIVE, load_data
from kaggle_extension_cell import run_streamed
from kaggle_single_cell import check_gpus, child_environment, ensure_environment, setup_command
from retrieval_tree_policy import ARMS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="/kaggle/input")
    parser.add_argument("--per-domain", type=int, default=50, choices=range(1, 51))
    parser.add_argument("--max-new", type=int, default=256, choices=range(1, 257))
    parser.add_argument("--arms", nargs="+", default=list(ARMS), choices=tuple(ARMS))
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--revision", help="Full commit SHA when using a verified source archive")
    args = parser.parse_args()
    if args.revision and not re.fullmatch(r"[0-9a-f]{40}", args.revision):
        parser.error("--revision must be a full Git commit SHA")
    load_data(args.input)
    if args.resume and not args.resume.is_file():
        raise FileNotFoundError(args.resume)
    check_gpus()
    repo = Path(__file__).resolve().parents[1]
    if (repo/".git").exists():
        rev = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
        if args.revision and args.revision != rev:
            raise ValueError("--revision differs from the checked-out Git commit")
    else:
        rev = args.revision
        if not rev or (repo/"REVISION.txt").read_text(encoding="ascii").strip()!=rev:
            raise ValueError("Source archive revision does not match --revision")
    out = Path("/kaggle/working") / f"retrieval_tree_{args.per_domain}x2_{args.max_new}_{rev[:10]}"
    out.mkdir(parents=True, exist_ok=True)
    venv = Path("/tmp/retrieval-tree-100-venv")
    log = out / "setup.log"
    python = ensure_environment(venv, log)
    marker = venv / "installed-revision"
    if not marker.is_file() or marker.read_text() != rev:
        setup_command([str(python), "-m", "pip", "install", "torch==2.9.0", "--index-url",
                       "https://download.pytorch.org/whl/cu126"], log)
        setup_command([str(python), "-m", "pip", "install", "-r", str(repo/"requirements-kaggle.txt")], log)
        setup_command([str(python), "-m", "pip", "install", "--no-deps", "-e", str(repo)], log)
        marker.write_text(rev)
    env = child_environment(os.environ)
    env.setdefault("HF_HOME", "/tmp/retrieval-tree-100-hf")
    env["OMP_NUM_THREADS"] = "2"
    command = [str(python), "-u", str(repo/"scripts/benchmark_retrieval_tree_100.py"), "--input", args.input,
               "--output", str(out), "--revision", rev, "--per-domain", str(args.per_domain),
               "--max-new", str(args.max_new), "--arms", *args.arms]
    if args.resume:
        command.extend(("--resume", str(args.resume)))
    code = run_streamed(command, cwd=repo, env=env, log_path=out/"run.log")
    if code:
        raise SystemExit(code)
    print(out/ARCHIVE, flush=True)


if __name__ == "__main__":
    main()
