"""Launch a MimirDraft session on Kaggle T4 x2, score it and pack every file. Needs no attached data.
Session 1: mimir_session.py. Session 2: mimir_session2.py, one process per model pair; its Llama part needs HF_TOKEN.
Session 3: mimir_session3.py. Session 4: its second half of Spec-Bench, scored together with the first."""

import argparse
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter

from kaggle_extension_cell import run_streamed
from kaggle_full_eval import prepare
from kaggle_single_cell import check_gpus
from mimir_session import pack

# archive, output folder, driver, one argument list per process, scorer, folders of results
SESSIONS = {1: ("mimir_session1.zip", "mimir_s1", "mimir_session.py", ([],), "mimir_score.py", ("speed",)),
            2: ("mimir_session2.zip", "mimir_s2", "mimir_session2.py", (["--models", "qwen"], ["--models", "llama"]), "mimir_score2.py", ("code", "switch", "llama")),
            3: ("mimir_session3.zip", "mimir_s3", "mimir_session3.py", ([],), "mimir_score3.py", ("holdout", "spec")),
            4: ("mimir_session4.zip", "mimir_s4", "mimir_session3.py", (["--part", "2"],), "mimir_score_spec.py", ("spec",))}


def find_resume(folder, session=1):
    """An earlier session's results under `folder`: the ZIP, or the folder Kaggle unpacked it into."""
    archive, *_, names = SESSIONS[session]
    hits = sorted(folder.rglob(archive)) or sorted(m.parent for m in folder.rglob("manifest.json") if any((m.parent/n).is_dir() for n in names))
    if len(hits) != 1:
        raise SystemExit(f"Expected one {archive} under {folder}, found {hits}")
    return hits[0]


def main():
    started = perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--session", type=int, choices=tuple(SESSIONS), default=1)
    parser.add_argument("--hours", type=float, default=11.)
    parser.add_argument("--resume", type=Path, help="folder holding an earlier session's output")
    parser.add_argument("--output-root", type=Path, default=Path("/kaggle/working"))
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    if subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, cwd=repo).strip() != args.revision:
        raise ValueError("Source revision does not match the requested commit")
    if not (shutil.which("g++") or shutil.which("clang++")):
        raise SystemExit("This image has no C++ compiler")
    archive, folder, driver, processes, scorer, _ = SESSIONS[args.session]
    resume = find_resume(args.resume, args.session) if args.resume else None
    check_gpus()
    out = args.output_root/folder
    out.mkdir(parents=True, exist_ok=True)
    python, env = prepare(repo, args.revision, out)
    base = [str(python), "-u", str(repo/"scripts"/driver), "--output", str(out), "--revision", args.revision]
    if args.session == 2 and run_streamed([*base, "--models", "access"], cwd=repo, env=env, log_path=out/"access.log"):
        raise SystemExit("Stopped before any GPU work: a model cannot be downloaded (see above)")
    code = 0
    for i, extra in enumerate(processes):       # the first failure or pause ends the session; finished prompts are kept
        command = [*base, *extra, "--hours", f"{args.hours - (perf_counter()-started)/3600:.3f}"]
        if resume and not i:                    # the first process restores the files of every phase
            command += ["--resume", str(resume)]
        code = run_streamed(command, cwd=repo, env=env, log_path=out/("run.log" if len(processes) == 1 else f"run_{extra[-1]}.log"))
        if code:
            break
    if (out/"manifest.json").is_file():
        if run_streamed([str(python), "-u", str(repo/"scripts"/scorer), str(out), "--out", str(out)], cwd=repo, env=env, log_path=out/"score.log"):
            print("Scoring failed; the raw results are packed and can be scored offline.", flush=True)
        pack(out, archive)
    if code not in (0, 3):
        sys.exit(code)
    print(f"{'Finished' if code == 0 else 'Paused at the time budget; save this output and run again with RESUME'}. Download: {out/archive}", flush=True)


if __name__ == "__main__":
    main()
