"""Launch a MimirDraft session on Kaggle T4 x2, score it and pack every file. Needs no attached data.
Session 1: mimir_session.py. Session 2: mimir_session2.py, one process per model pair; its Llama part needs HF_TOKEN.
Session 3: mimir_session3.py. Session 4: its second half of Spec-Bench, scored together with the first.
Sessions 5-8: mimir_session5.py, published baselines on math, code, Llama and the 300 holdout prompts; session 7 needs HF_TOKEN and ends with EAGLE-3.
Sessions 9 and 10: scenario 6, the same driver on the holdout prompts and on Llama (HF_TOKEN, EAGLE-3). Session 11: the holdout prompts,
MimirDraft and the fixed policies with the earlier stop rule. Session 12: scenario 9, mimir_scenario9.py.
Session 13: what session 12 left open, mimir_scenario9b.py.
Sessions 14 and 15: scenarios 10 and 11, mimir_packs.py, one process per package; session 14 ends with Llama and needs HF_TOKEN.
Session 16: scenario 11, packages A2 and D, then what the script leaves for spare time, the same driver.
Session 17: scenario 12, a guide that changes and nodes for the target, the same driver.
Session 18: scenario 13, packages A (subsets of the sources) and B (the missing cells of "Adding sources"), the same driver.
Session 19: scenario 13, what was added to package A on 2/1 and package E. Session 20: package D, Spec-Bench. Session 21: package C, the main table on
Qwen and on Llama; it needs HF_TOKEN. The same driver."""

import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from time import perf_counter

from kaggle_extension_cell import run_streamed
from kaggle_full_eval import prepare
from kaggle_single_cell import check_gpus, setup_command
from mimir_session import pack

# archive, output folder, driver, one argument list per process, scorer, folders of results
SESSIONS = {1: ("mimir_session1.zip", "mimir_s1", "mimir_session.py", ([],), "mimir_score.py", ("speed",)),
            2: ("mimir_session2.zip", "mimir_s2", "mimir_session2.py", (["--models", "qwen"], ["--models", "llama"]), "mimir_score2.py", ("code", "switch", "llama")),
            3: ("mimir_session3.zip", "mimir_s3", "mimir_session3.py", ([],), "mimir_score3.py", ("holdout", "spec")),
            4: ("mimir_session4.zip", "mimir_s4", "mimir_session3.py", (["--part", "2"],), "mimir_score_spec.py", ("spec",)),
            **{n: (f"mimir_session{n}.zip", f"mimir_s{n}", "mimir_session5.py", (["--setting", name],), "mimir_score5.py", (name,))
               for n, name in ((5, "math"), (6, "code"), (7, "llama"), (8, "holdout"))},
            **{n: (f"mimir_session{n}.zip", f"mimir_s{n}", "mimir_session5.py", (["--setting", name],), "mimir_score6.py", (name,))
               for n, name in ((9, "holdout6"), (10, "llama6"), (11, "holdout_cost"))},
            12: ("mimir_session12.zip", "mimir_s12", "mimir_scenario9.py", ([],), "mimir_score9.py", ("scenario9",)),
            13: ("mimir_session13.zip", "mimir_s13", "mimir_scenario9b.py", ([],), "mimir_score9b.py", ("scenario9b",)),
            14: ("mimir_session14.zip", "mimir_s14", "mimir_packs.py", (["--pack", "A"], ["--pack", "L"]), "mimir_score11.py", ("A", "L")),
            15: ("mimir_session15.zip", "mimir_s15", "mimir_packs.py", (["--pack", "B"], ["--pack", "C"]), "mimir_score11.py", ("B", "C")),
            16: ("mimir_session16.zip", "mimir_s16", "mimir_packs.py", (["--pack", "M"], ["--pack", "D"], ["--pack", "R"]), "mimir_score11.py", ("M", "D", "R0", "R1", "R2")),
            17: ("mimir_session17.zip", "mimir_s17", "mimir_packs.py", (["--pack", "N"],), "mimir_score11.py", ("N",)),
            18: ("mimir_session18.zip", "mimir_s18", "mimir_packs.py", (["--pack", "P"], ["--pack", "U"]), "mimir_score11.py", ("P", "U")),
            19: ("mimir_session19.zip", "mimir_s19", "mimir_packs.py", (["--pack", "V"], ["--pack", "Q"], ["--pack", "O"], ["--pack", "E"]), "mimir_score11.py", ("V", "Q", "O1", "O2", "O3")),
            20: ("mimir_session20.zip", "mimir_s20", "mimir_packs.py", (["--pack", "T"],), "mimir_score11.py", ("T",)),
            21: ("mimir_session21.zip", "mimir_s21", "mimir_packs.py", (["--pack", "I"], ["--pack", "J"]), "mimir_score11.py", ("I", "J"))}
ACCESS = {2: ["--models", "access"], 7: ["--setting", "access"], 10: ["--setting", "access"], 14: ["--pack", "access"], 21: ["--pack", "access"]}     # check the gated models before any GPU work
SUFFIX_TOOLS = ("nanobind==2.9.2", "cmake==3.31.6", "ninja==1.11.1.4")


def eagle(repo, revision, out, hours, setting="llama"):
    """EAGLE-3 on the prompts of the finished Llama session, in its own environment. A failure here keeps the session's results."""
    from mimir_session5 import COST, EAGLE_TREE, OURS, export_for_eagle
    folder = Path(tempfile.mkdtemp(prefix="eagle_prompts_"))
    export_for_eagle(out, folder, setting)
    if hours < 2:       # it takes about 1.5 hours; a partial run cannot be compared
        print(f"EAGLE-3 skipped: {hours:.1f} h left. Save this output and run again with RESUME.", flush=True)
        return 3
    return subprocess.run([sys.executable, "-u", str(repo/"scripts/kaggle_eagle3.py"), "--prompts", str(folder), "--script", "eagle3_tune.py", "--revision", revision,
                           "--output-root", str(out/"eagle"), "--hours", f"{hours:.3f}", "--extra", "--method", COST if setting == "llama6" else OURS, "--tree", *map(str, EAGLE_TREE)], cwd=repo).returncode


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
    if args.session >= 5:
        setup_command([str(python), "-m", "pip", "install", *SUFFIX_TOOLS], out/"setup.log")
    if args.session in ACCESS and run_streamed([*base, *ACCESS[args.session]], cwd=repo, env=env, log_path=out/"access.log"):
        raise SystemExit("Stopped before any GPU work: a model cannot be downloaded (see above)")
    code = 0
    for i, extra in enumerate(processes):       # the first failure or pause ends the session; finished prompts are kept
        command = [*base, *extra, "--hours", f"{args.hours - (perf_counter()-started)/3600:.3f}"]
        if resume and not i:                    # the first process restores the files of every phase
            command += ["--resume", str(resume)]
        code = run_streamed(command, cwd=repo, env=env, log_path=out/("run.log" if len(processes) == 1 else f"run_{extra[-1]}.log"))
        if code:
            break
    if args.session in (7, 10) and code == 0:
        pack(out, archive)
        code = eagle(repo, args.revision, out, args.hours - (perf_counter()-started)/3600, SESSIONS[args.session][-1][0])
        if code not in (0, 3):
            print(f"EAGLE-3 failed (exit code {code}); the other results are complete and packed.", flush=True)
            code = 0
    if (out/"manifest.json").is_file():
        if run_streamed([str(python), "-u", str(repo/"scripts"/scorer), str(out), "--out", str(out)], cwd=repo, env=env, log_path=out/"score.log"):
            print("Scoring failed; the raw results are packed and can be scored offline.", flush=True)
        pack(out, archive)
    if code not in (0, 3):
        sys.exit(code)
    print(f"{'Finished' if code == 0 else 'Paused at the time budget; save this output and run again with RESUME'}. Download: {out/archive}", flush=True)


if __name__ == "__main__":
    main()
