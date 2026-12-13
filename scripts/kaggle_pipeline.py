"""Run the generality checks on Kaggle T4 x2 as a queue of stages, resuming across sessions.

Stages (docs/MEMORY_E2E_PREDICTIONS.vi.md, P9-P18):
  llama_corpus  Llama 3.1-8B answers the 3,000 memory prompts and the 16 seed problems (memory_corpus.py)
  llama_memory  E2E suite memory_llama on that bundle
  code_corpus   Qwen2.5-7B answers the 3,000 code memory prompts and the 16 code seeds
  code_memory   E2E suite memory_code on that bundle
  related_mem   E2E suite related_mem: SuffixDecoding and REST given the same memory corpus as the method
Groups: A = llama_corpus,llama_memory; B = code_corpus,code_memory; C = related_mem. Two notebooks can run
"A,B" and "C" at the same time.

Each stage writes under <output-root>/pipeline/<stage>/ and leaves a DONE file once its archive is complete.
With --resume pointing at an earlier session's output (attached as an input), finished stages are copied and
skipped and an unfinished stage continues from its checkpoint. The queue stops when the session budget is spent;
run the same cell again with RESUME set to that session's output.
"""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter
from zipfile import ZipFile

ORDER = ("llama_corpus", "llama_memory", "code_corpus", "code_memory", "related_mem")
GROUPS = {"A": ("llama_corpus", "llama_memory"), "B": ("code_corpus", "code_memory"), "C": ("related_mem",)}
CORPUS = {"llama_corpus": ("llama", "math"), "code_corpus": ("qwen", "code")}
EVAL = {"llama_memory": ("memory_llama", "llama_corpus"), "code_memory": ("memory_code", "code_corpus"),
        "related_mem": ("related_mem", None)}
GATED = ("llama_corpus", "llama_memory")
MIN_HOURS = 0.75      # do not start a stage with less than this left in the session


def expand(spec):
    """'A,C' or 'llama_corpus,code_memory' -> stages in pipeline order, dependencies included."""
    wanted = set()
    for item in (x.strip() for x in spec.split(",") if x.strip()):
        if item in GROUPS:
            wanted.update(GROUPS[item])
        elif item in ORDER:
            wanted.add(item)
        else:
            raise ValueError(f"Unknown stage or group {item!r}; use {sorted(GROUPS)} or {list(ORDER)}")
    for stage in list(wanted):
        dep = EVAL.get(stage, (None, None))[1]
        if dep:
            wanted.add(dep)
    if not wanted:
        raise ValueError("No stage selected")
    return [s for s in ORDER if s in wanted]


def stage_dir(root, stage):
    return Path(root)/"pipeline"/stage


def find_prior(resume, stage):
    """The stage folder inside an earlier session's output (any depth), or None."""
    if resume is None:
        return None
    hits = sorted(p for p in Path(resume).rglob(stage) if p.is_dir() and p.parent.name == "pipeline")
    return hits[-1] if hits else None


def only(folder, name):
    hits = sorted(Path(folder).rglob(name)) if folder is not None and Path(folder).exists() else []
    if len(hits) > 1:
        raise ValueError(f"More than one {name} under {folder}: {hits}")
    return hits[0] if hits else None


def corpus_finished(archive):
    if archive is None:
        return False
    with ZipFile(archive) as z:
        return bool(json.loads(z.read("manifest.json")).get("finished"))


def eval_finished(archive):
    if archive is None:
        return False
    with ZipFile(archive) as z:
        return bool(json.loads(z.read("summary.json")).get("finished"))


def done(stage, folder):
    if stage in CORPUS:
        return corpus_finished(only(folder, "memory_corpus.zip"))
    return eval_finished(only(folder, "full_eval_results.zip"))


def drop_llama_weights(hf_home):
    """Free disk once the Llama stages are over (about 18 GB of weights)."""
    for path in sorted((Path(hf_home)/"hub").glob("models--meta-llama--*")):
        shutil.rmtree(path, ignore_errors=True)
        print(f"Removed {path.name} from the model cache", flush=True)


def command_for(stage, args, root, prior, scripts):
    remaining = args.hours - (perf_counter() - args.started) / 3600
    if stage in CORPUS:
        family, workload = CORPUS[stage]
        cmd = [sys.executable, "-u", str(scripts/"kaggle_memory_corpus.py"), "--revision", args.revision,
               "--hours", f"{remaining:.3f}", "--family", family, "--workload", workload,
               "--output-root", str(stage_dir(root, stage))]
        if workload == "math":
            cmd += ["--seed-input", args.input]
        checkpoint = only(prior, "memory_corpus.zip")
    else:
        suite, dep = EVAL[stage]
        cmd = [sys.executable, "-u", str(scripts/"kaggle_full_eval.py"), "--input", args.input,
               "--revision", args.revision, "--suite", suite, "--max-new", "256", "--hours", f"{remaining:.3f}",
               "--output-root", str(stage_dir(root, stage))]
        if dep:
            bundle = only(stage_dir(root, dep), "memory_corpus.zip")
            if not corpus_finished(bundle):
                raise RuntimeError(f"{stage} needs the finished {dep} bundle")
            cmd += ["--bundle", str(bundle)]
        checkpoint = only(prior, "full_eval_results.zip")
    if checkpoint is not None:
        cmd += ["--resume", str(checkpoint)]
    return cmd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--input", required=True, help="pinned seed data (the e2e-60 dataset)")
    parser.add_argument("--stages", required=True, help="groups A, B, C or stage names, comma-separated")
    parser.add_argument("--hours", type=float, default=11.0)
    parser.add_argument("--resume", type=Path, help="an earlier session's output folder")
    parser.add_argument("--output-root", type=Path, default=Path("/kaggle/working"))
    args = parser.parse_args()
    args.started = perf_counter()
    stages = expand(args.stages)
    if any(s in GATED for s in stages) and not os.environ.get("HF_TOKEN"):
        raise RuntimeError("The Llama stages need a Hugging Face token with access to meta-llama: add the Kaggle "
                           "secret HF_TOKEN (Add-ons > Secrets) and attach it to this notebook")
    if args.resume is not None and not args.resume.is_dir():
        raise FileNotFoundError(args.resume)
    os.environ.setdefault("HF_HOME", "/tmp/pipeline-hf")
    scripts = Path(__file__).resolve().parent
    root = args.output_root
    print("Stages:", ", ".join(stages), flush=True)
    for stage in stages:
        dest = stage_dir(root, stage)
        if (dest/"DONE").is_file():
            print(f"{stage}: already done", flush=True)
            continue
        prior = find_prior(args.resume, stage)
        if prior is not None and (prior/"DONE").is_file():
            shutil.copytree(prior, dest, dirs_exist_ok=True)
            print(f"{stage}: done in an earlier session, copied", flush=True)
            continue
        if stage not in GATED and any(s in GATED for s in stages):
            drop_llama_weights(os.environ["HF_HOME"])
        left = args.hours - (perf_counter() - args.started) / 3600
        if left < MIN_HOURS:
            print(f"Stopping before {stage}: {left:.2f} h left in this session. Save the output and run the cell "
                  "again with RESUME set to it.", flush=True)
            return
        dest.mkdir(parents=True, exist_ok=True)
        cmd = command_for(stage, args, root, prior, scripts)
        print(f"== {stage} ==", flush=True)
        code = subprocess.run(cmd, cwd=scripts.parent).returncode
        if code:
            raise SystemExit(f"{stage} failed with exit code {code}; see the logs under {dest}")
        if not done(stage, dest):
            print(f"{stage} paused before finishing. Save the output and run the cell again with RESUME set to "
                  "it.", flush=True)
            return
        (dest/"DONE").write_text("ok\n")
        print(f"{stage}: finished", flush=True)
    print("All selected stages finished:", ", ".join(stages), flush=True)


if __name__ == "__main__":
    main()
