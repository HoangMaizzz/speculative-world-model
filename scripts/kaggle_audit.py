"""Run scripts/fp16_audit.py on Kaggle T4 x2 in the shared venv (review round 2, P41)."""

import argparse
from pathlib import Path
import re
import subprocess
import sys

from benchmark_online_corpus import load_data
from kaggle_extension_cell import run_streamed
from kaggle_full_eval import prepare
from kaggle_single_cell import check_gpus


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--output-root", type=Path, default=Path("/kaggle/working"))
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    if not re.fullmatch("[a-f0-9]{40}", args.revision):
        parser.error("Expected a full Git commit SHA")
    actual = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, cwd=repo).strip() \
        if (repo/".git").exists() else (repo/"REVISION.txt").read_text(encoding="ascii").strip()
    if actual != args.revision:
        raise ValueError("Source revision does not match the requested commit")
    load_data(args.input)
    check_gpus()
    out = args.output_root/f"fp16_audit_{args.revision[:10]}"
    out.mkdir(parents=True, exist_ok=True)
    python, env = prepare(repo, args.revision, out)
    code = run_streamed([str(python), "-u", str(repo/"scripts/fp16_audit.py"), "--input", args.input, "--output",
                         str(out), "--revision", args.revision], cwd=repo, env=env, log_path=out/"run.log")
    if code:
        raise SystemExit(code)


if __name__ == "__main__":
    sys.exit(main())
