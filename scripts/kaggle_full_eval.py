"""Launch the full 200-prompt evaluation on Kaggle T4 x2, then build the report.

If the session time budget runs out the driver pauses cleanly (exit code 3): the partial results and
report are still written, and the same cell with RESUME pointing at full_eval_results.zip continues."""

import argparse
import os
from pathlib import Path
import re
import subprocess
from time import perf_counter

from benchmark_full_eval import (ARCHIVE, BUNDLE_SUITES, FOLLOWUP_SUITES, MEMORY_SUITES, REVIEW2_SUITES, ROUND3_SUITES,
                                  SUITES, TABLE_SUITES)
from benchmark_online_corpus import load_data
from kaggle_extension_cell import run_streamed
from kaggle_single_cell import check_gpus, child_environment, ensure_environment, setup_command


def prepare(repo, revision, out):
    """The shared Kaggle venv at this revision; returns its python and the child environment."""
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
    env["PATH"] = os.pathsep.join((str(python.parent), env.get("PATH", "")))
    return python, env


def main():
    started = perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--suite", choices=tuple(SUITES), default="main")
    parser.add_argument("--max-new", type=int, default=256, choices=range(1, 1025))
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--hours", type=float, default=11.0)
    parser.add_argument("--bundle", type=Path, help="corpus bundle for memory_llama / memory_code")
    parser.add_argument("--output-root", type=Path, default=Path("/kaggle/working"))
    parser.add_argument("--replay-of", type=Path, help="Extension 1: replay this finished session without P")
    args = parser.parse_args()
    if (args.suite in BUNDLE_SUITES) != (args.bundle is not None):
        parser.error(f"--bundle is required for {BUNDLE_SUITES} and only for them")
    if args.hours <= 0:
        parser.error("--hours must be positive")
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
    if args.bundle is None or args.suite == "holdout_mixed":
        load_data(args.input)
    elif not args.bundle.exists():
        raise FileNotFoundError(args.bundle)
    if args.resume and not args.resume.is_file():
        raise FileNotFoundError(args.resume)
    check_gpus()
    label = args.suite.replace("-", "_") + ("_replay" if args.replay_of else "")
    if args.replay_of and not args.replay_of.exists():     # a results ZIP, or the folder Kaggle unpacks it into
        raise FileNotFoundError(args.replay_of)
    out = args.output_root / f"full_eval_200_{label}_{args.max_new}_{revision[:10]}"
    out.mkdir(parents=True, exist_ok=True)
    python, env = prepare(repo, revision, out)
    log = out/"setup.log"
    build_marker = Path("/tmp/frontier-e2e-venv")/"suffix-build-tools-revision"
    if args.suite in ("related", "related_mem", *TABLE_SUITES) and (not build_marker.is_file() or build_marker.read_text() != revision):
        setup_command([str(python), "-m", "pip", "install", "nanobind==2.9.2", "cmake==3.31.6", "ninja==1.11.1.4"], log)
        build_marker.write_text(revision)
    remaining_hours = args.hours - (perf_counter() - started) / 3600
    if remaining_hours <= 0:
        raise RuntimeError("Session budget elapsed during environment setup")
    command = [str(python), "-u", str(repo/"scripts/benchmark_full_eval.py"), "--input", args.input,
               "--output", str(out), "--revision", revision, "--suite", args.suite, "--max-new", str(args.max_new),
               "--hours", str(remaining_hours)]
    if args.resume:
        command.extend(("--resume", str(args.resume)))
    if args.bundle:
        command.extend(("--bundle", str(args.bundle)))
    if args.replay_of:
        command.extend(("--replay-of", str(args.replay_of)))
    code = run_streamed(command, cwd=repo, env=env, log_path=out/"run.log")
    if code not in (0, 3):
        raise SystemExit(code)
    if args.replay_of:
        print(out/"replay.json", flush=True)
        return
    if (out/ARCHIVE).is_file():
        reporter = "memory_e2e_report.py" if args.suite in MEMORY_SUITES else "full_eval_report.py"
        report = [str(python), "-u", str(repo/"scripts"/reporter), str(out/ARCHIVE), "--output", str(out)]
        report_code = run_streamed(report, cwd=repo, env=env, log_path=out/"report.log")
        if report_code and args.suite in REVIEW2_SUITES + ROUND3_SUITES + FOLLOWUP_SUITES:   # results are complete; analysed offline
            print(f"Report step failed ({report_code}); the results ZIP is complete and is analysed offline.",
                  flush=True)
        elif report_code:
            raise SystemExit(report_code)
    print(out/ARCHIVE, out/("memory_e2e_analysis.zip" if args.suite in MEMORY_SUITES else "full_eval_analysis.zip"),
          flush=True)
    if code == 3:
        print("Paused before finishing: save the output, then rerun with RESUME set to the ZIP above.", flush=True)


if __name__ == "__main__":
    main()
