"""Kaggle launcher for the long chain-of-thought suffix-reuse headroom test (T4 x2).

Sets up the pinned environment, collects the traces (scripts/longcot_reuse_traces.py) and runs the CPU analysis
(scripts/longcot_reuse_analysis.py). Exit code 3 from the trace step means the time budget ran out: the partial
archive is analysed anyway, and rerunning the cell with RESUME set to longcot_reuse_traces.zip continues.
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
    parser.add_argument("--max-new", type=int, default=4096)
    parser.add_argument("--hours", type=float, default=9.0)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--smoke", action="store_true")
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
    tag = "smoke" if args.smoke else f"{args.max_new}"
    out = Path("/kaggle/working") / f"longcot_reuse_{tag}_{args.revision[:10]}"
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
    env.setdefault("HF_HOME", "/tmp/longcot-reuse-hf")
    env["OMP_NUM_THREADS"] = "2"
    env["PATH"] = os.pathsep.join((str(python.parent), env.get("PATH", "")))
    remaining = args.hours - (perf_counter() - started) / 3600
    if remaining <= 0:
        raise RuntimeError("Session budget elapsed during environment setup")
    traces = [str(python), "-u", str(repo/"scripts/longcot_reuse_traces.py"), "--output", str(out/"traces"),
              "--revision", args.revision, "--max-new", str(args.max_new), "--hours", str(remaining)]
    if args.resume:
        traces += ["--resume", str(args.resume)]
    if args.smoke:
        traces.append("--smoke")
    code = run_streamed(traces, cwd=repo, env=env, log_path=out/"traces.log")
    if code not in (0, 3):
        raise SystemExit(code)
    archive = out/"traces"/"longcot_reuse_traces.zip"
    analysis = [str(python), "-u", str(repo/"scripts/longcot_reuse_analysis.py"), str(archive),
                "--output", str(out/"analysis"), "--orders", "2" if args.smoke else "4"]
    analysis_code = run_streamed(analysis, cwd=repo/"scripts", env=env, log_path=out/"analysis.log")
    if analysis_code:
        raise SystemExit(analysis_code)
    print(archive, out/"analysis"/"longcot_reuse_analysis.zip", flush=True)
    if code == 3:
        print("Paused before all prompts finished: save the output, then rerun with RESUME set to the traces ZIP.",
              flush=True)


if __name__ == "__main__":
    main()
