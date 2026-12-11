"""Collect drafter hidden states on Kaggle T4 x2, then run the state-keyed memory replay on CPU."""

import argparse
import os
from pathlib import Path
import re
import subprocess

from collect_q_states import ARCHIVE, load_data
from kaggle_extension_cell import run_streamed
from kaggle_single_cell import check_gpus, child_environment, ensure_environment, setup_command


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--per-domain", type=int, default=50, choices=range(1, 51))
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--max-new", type=int, default=256, choices=range(1, 257))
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
    check_gpus()
    out = Path("/kaggle/working") / f"q_states_fuse_only_{args.offset}_{args.per_domain}x2_{args.max_new}_{revision[:10]}"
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
    collect = [str(python), "-u", str(repo/"scripts/collect_q_states.py"), "--input", args.input,
               "--output", str(out), "--revision", revision, "--per-domain", str(args.per_domain),
               "--max-new", str(args.max_new), "--offset", str(args.offset), "--arm", "fuse_only"]
    code = run_streamed(collect, cwd=repo, env=env, log_path=out/"collect.log")
    if code:
        raise SystemExit(code)
    replay = [str(python), "-u", str(repo/"scripts/q_state_knn_replay.py"), "--states", str(out/ARCHIVE),
              "--input", args.input, "--output", str(out/"q_state_knn_replay.json")]
    code = run_streamed(replay, cwd=repo, env=env, log_path=out/"replay.log")
    if code:
        raise SystemExit(code)
    print(out/ARCHIVE, out/"q_state_knn_replay.json", flush=True)


if __name__ == "__main__":
    main()
