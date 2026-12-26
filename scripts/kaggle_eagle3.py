"""Run scripts/eagle3_t4.py on Kaggle T4 x2 (task 5, P50-P54) in its own venv.

The official EAGLE code (SafeAILab/EAGLE, pinned commit below) needs torch 2.6.0 and transformers 4.53.1, which differ
from the method's venv, so it gets /tmp/eagle3-venv. The Llama target is downloaded at the revision the eagle_ref
suite ran with (from its manifest); the EAGLE-3 head is downloaded from the Hub and its file hashes are logged.
HF_TOKEN comes from the environment (the Kaggle secret) and is never printed.
"""

import argparse
import os
from pathlib import Path
import re
import subprocess
import sys

from kaggle_extension_cell import run_streamed
from kaggle_single_cell import check_gpus, child_environment, ensure_environment, setup_command

EAGLE_URL = "https://github.com/SafeAILab/EAGLE.git"
EAGLE_COMMIT = "cb7e0841fe0c206c6ed74a197ad5e2a1f13f5a2b"
PACKAGES = ["transformers==4.53.1", "accelerate==0.26.0", "safetensors", "huggingface_hub", "sentencepiece",
            "protobuf", "numpy", "tokenizers"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, default=None)
    parser.add_argument("--script", default="eagle3_t4.py", choices=("eagle3_t4.py", "eagle3_tune.py"))
    parser.add_argument("--revision", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--hours", type=float, default=10.)
    parser.add_argument("--extra", nargs=argparse.REMAINDER, default=[], help="last: arguments passed on to the script")
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    if not re.fullmatch("[a-f0-9]{40}", args.revision):
        parser.error("Expected a full Git commit SHA")
    actual = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, cwd=repo).strip() \
        if (repo/".git").exists() else (repo/"REVISION.txt").read_text(encoding="ascii").strip()
    if actual != args.revision:
        raise ValueError("Source revision does not match the requested commit")
    check_gpus()
    out = args.output_root/f"{Path(args.script).stem}_{args.revision[:10]}"
    out.mkdir(parents=True, exist_ok=True)
    log = out/"setup.log"
    venv = Path("/tmp/eagle3-venv")
    python = ensure_environment(venv, log)
    marker = venv/"installed"
    if not marker.is_file() or marker.read_text() != EAGLE_COMMIT:
        setup_command([str(python), "-m", "pip", "install", "torch==2.6.0", "--index-url",
                       "https://download.pytorch.org/whl/cu124"], log)
        setup_command([str(python), "-m", "pip", "install", *PACKAGES], log)
        marker.write_text(EAGLE_COMMIT)
    src = Path("/tmp/eagle3-src")
    if not (src/"COMMIT").is_file() or (src/"COMMIT").read_text().strip() != EAGLE_COMMIT:
        src.mkdir(parents=True, exist_ok=True)
        for cmd in (["git", "init", "-q"], ["git", "fetch", "--depth", "1", EAGLE_URL, EAGLE_COMMIT],
                    ["git", "checkout", "--detach", "-q", "FETCH_HEAD"]):
            setup_command(cmd if cmd[0] != "git" else ["git", "-C", str(src), *cmd[1:]], log)
        (src/"COMMIT").write_text(EAGLE_COMMIT + "\n")
    env = child_environment(os.environ)
    env.setdefault("HF_HOME", "/tmp/frontier-e2e-hf")
    env["OMP_NUM_THREADS"] = "2"
    bundle = ["--bundle", str(args.bundle)] if args.bundle else []
    code = run_streamed([str(python), "-u", str(repo/"scripts"/args.script), "--eagle-src", str(src), "--prompts",
                         str(args.prompts), *bundle, "--output", str(out), "--revision",
                         args.revision, "--hours", f"{max(args.hours - .2, .1):.3f}", *args.extra],
                        cwd=repo, env=env, log_path=out/"run.log")
    if code:
        raise SystemExit(code)


if __name__ == "__main__":
    sys.exit(main())
