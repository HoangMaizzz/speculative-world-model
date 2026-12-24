"""Launch MimirDraft session 1 (mimir_session.py) on Kaggle T4 x2, score it and pack every file. Needs no attached data."""

import argparse
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter

from kaggle_extension_cell import run_streamed
from kaggle_full_eval import prepare
from kaggle_single_cell import check_gpus
from mimir_session import ARCHIVE, pack


def find_resume(folder):
    """An earlier session's results under `folder`: the ZIP, or the folder Kaggle unpacked it into."""
    hits = sorted(folder.rglob(ARCHIVE)) or sorted(m.parent for m in folder.rglob("manifest.json") if (m.parent/"speed").is_dir())
    if len(hits) != 1:
        raise SystemExit(f"Expected one {ARCHIVE} under {folder}, found {hits}")
    return hits[0]


def main():
    started = perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--hours", type=float, default=11.)
    parser.add_argument("--resume", type=Path, help="folder holding an earlier session's output")
    parser.add_argument("--output-root", type=Path, default=Path("/kaggle/working"))
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    if subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, cwd=repo).strip() != args.revision:
        raise ValueError("Source revision does not match the requested commit")
    if not (shutil.which("g++") or shutil.which("clang++")):
        raise SystemExit("This image has no C++ compiler")
    resume = find_resume(args.resume) if args.resume else None
    check_gpus()
    out = args.output_root/"mimir_s1"
    out.mkdir(parents=True, exist_ok=True)
    python, env = prepare(repo, args.revision, out)
    command = [str(python), "-u", str(repo/"scripts/mimir_session.py"), "--output", str(out), "--revision", args.revision,
               "--hours", f"{args.hours - (perf_counter()-started)/3600:.3f}"]
    if resume:
        command += ["--resume", str(resume)]
    code = run_streamed(command, cwd=repo, env=env, log_path=out/"run.log")
    if (out/"manifest.json").is_file():
        if run_streamed([str(python), "-u", str(repo/"scripts/mimir_score.py"), str(out), "--out", str(out)], cwd=repo, env=env, log_path=out/"score.log"):
            print("Scoring failed; the raw results are packed and can be scored offline.", flush=True)
        pack(out)
    if code not in (0, 3):
        sys.exit(code)
    print(f"{'Finished' if code == 0 else 'Paused at the time budget; save this output and run again with RESUME'}. Download: {out/ARCHIVE}", flush=True)


if __name__ == "__main__":
    main()
