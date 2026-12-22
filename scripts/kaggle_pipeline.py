"""Run the generality checks on Kaggle T4 x2 as a queue of stages, resuming across sessions.

Stages (docs/MEMORY_E2E_PREDICTIONS.vi.md, P9-P18):
  llama_corpus  Llama 3.1-8B answers the 3,000 memory prompts and the 16 seed problems (memory_corpus.py)
  llama_memory  E2E suite memory_llama on that bundle
  code_corpus   Qwen2.5-7B answers the 3,000 code memory prompts and the 16 code seeds
  code_memory   E2E suite memory_code on that bundle
  related_mem   E2E suite related_mem: SuffixDecoding and REST given the same memory corpus as the method
  qwen_cluster  E2E suite cluster_qwen (P19-P25): cluster memory, Qwen pair on math, pinned corpus
  code_cluster  E2E suite cluster_code: the same on code, with the finished code bundle
  llama_cluster E2E suite cluster_llama: the same with the Llama pair on math, with the finished Llama bundle
  placement     E2E suite placement (P26-P33): Ouroboros gamma 4/16 against the in-drafter tree, memory x stop 2x2,
                width 64; Qwen pair on math, pinned corpus, no bundle (group P)
  staged        E2E suite staged (P34-P37): Staged-SD-style chain + static store vs the in-drafter tree, the
                fake-candidate intervention, Ouroboros with the corpus; Qwen math, Main prompts
  long          E2E suite long (P38): the method with up to 512 new tokens on 50 + 50 Main prompts
  audit         FP16/FP32 audit of tree-packed vs sequential drafter logits (P41), scripts/fp16_audit.py
  holdout       E2E suite holdout_mixed (P39): 300 new math + code prompts in one stream, memory = both corpora
                (needs the finished qwen/code bundle under --bundles)
  fp32          E2E suite fp32_small (P40): Qwen2.5-0.5B -> 1.5B in FP32 and FP16
  llama_staged  E2E suite staged_llama (P42): the staged comparison with the Llama pair (needs the llama/math bundle
                and HF_TOKEN)
  eagle_ours    E2E suite eagle_ref: target, fixed2_stop, fixed2_stop+mem_all on the Llama pair (task 5; needs the
                llama/math bundle and HF_TOKEN)
  eagle_tune    EAGLE-3 with its draft tree tuned for T4 (scripts/eagle3_tune.py, P76-P78): sweep 7 trees on 40 prompts,
                then naive / default tree / best tree on all 200 eagle_ref prompts. Needs the finished eagle_ref
                results (full_eval_results ZIP of an earlier E session) under --bundles or --input, and HF_TOKEN
  eagle3        the official EAGLE-3 head on the same prompts, alone and with a memory branch, in its own venv
                (scripts/kaggle_eagle3.py, P50-P54); runs after eagle_ours, whose results ZIP gives the prompts
  table_qwen    round 3 main table on Qwen math (P58-P64): every baseline, the method, its memory and its
                self-calibrating ranking in one session
  loo_qwen      round 3: the method with each memory source left out, Qwen math (P61-P62)
  table_code    the round 3 main table on Qwen code (needs the qwen/code bundle)
  table_llama   the round 3 main table on Llama math (needs the llama/math bundle and HF_TOKEN)
  decoy         follow-up (P65): fake candidates at weight 0 / half / full beside the clean arm, Qwen math
  order1..3     follow-up (P67): fixed2_stop with and without the corpus over three independently reset prompt orders
  eos           follow-up (P68): target and the method up to 1,024 new tokens on 50 + 50 Main prompts
  llama_grid    follow-up (P66): the full Llama 2x2, chain vs tree x static store vs all sources (llama/math bundle,
                HF_TOKEN)
Group M3 = decoy, order1, order2, order3, eos (seed data only); group M4 = llama_grid. Run after M1/M2, in parallel.
Group M1 = table_qwen, loo_qwen (seed data only); group M2 = table_code, table_llama (both bundles, HF_TOKEN). The two
can run in two notebooks at the same time.
Group R1 = staged, long, audit; group R2 = holdout, fp32, llama_staged; group E = eagle_ours, eagle3. The two can run in two notebooks at the
same time (Kaggle allows two GPU batch sessions at once): R1 needs only the seed data, R2 also the two bundles.
Group K = the three cluster stages. They read the bundles of the earlier sessions from --bundles (any folder below
it holding memory_corpus.zip, told apart by the family and workload in each manifest), or from this output's own
corpus stages.
Groups: A = llama_corpus,llama_memory; B = code_corpus,code_memory; C = related_mem. Two notebooks can run
"A,B" and "C" at the same time. B runs before A: while B runs the user's Meta licence request can still be pending,
and before the first Llama stage the queue checks every 10 minutes whether the HF token can read both Llama
repositories, starting A as soon as it can (or stopping cleanly when too little session time is left).

Each stage writes under <output-root>/pipeline/<stage>/ and leaves a DONE file once its archive is complete.
With --resume pointing at an earlier session's output (attached as an input), finished stages are copied and
skipped and an unfinished stage continues from its checkpoint. The queue stops when the session budget is spent;
run the same cell again with RESUME set to that session's output.
"""

import argparse
import json
import os
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter
from zipfile import ZipFile

ORDER = ("code_corpus", "code_memory", "llama_corpus", "llama_memory", "related_mem",
         "qwen_cluster", "code_cluster", "llama_cluster", "placement",
         "staged", "long", "audit", "holdout", "fp32", "llama_staged", "eagle_ours", "eagle3", "eagle_tune",
         "table_qwen", "loo_qwen", "table_code", "table_llama", "decoy", "order1", "order2", "order3", "eos",
         "llama_grid", "m5", "m5_replay", "m5_rereplay", "m5_code", "m5_code_replay", "m5_llama", "m5_llama_replay")
GROUPS = {"A": ("llama_corpus", "llama_memory"), "B": ("code_corpus", "code_memory"), "C": ("related_mem",),
          "K": ("qwen_cluster", "code_cluster", "llama_cluster"), "P": ("placement",),
          "R1": ("staged", "long", "audit"), "R2": ("holdout", "fp32", "llama_staged"),
          "E": ("eagle_ours", "eagle3"), "ET": ("eagle_tune",), "M1": ("table_qwen", "loo_qwen"), "M2": ("table_code", "table_llama"),
          "M3": ("decoy", "order1", "order2", "order3", "eos"), "M4": ("llama_grid",),
          "M5": ("m5", "m5_replay"),
          "M6": ("m5_rereplay", "m5_code", "m5_code_replay", "m5_llama", "m5_llama_replay")}
CORPUS = {"llama_corpus": ("llama", "math"), "code_corpus": ("qwen", "code")}
EVAL = {"llama_memory": ("memory_llama", "llama_corpus"), "code_memory": ("memory_code", "code_corpus"),
        "related_mem": ("related_mem", None), "qwen_cluster": ("cluster_qwen", None),
        "code_cluster": ("cluster_code", None), "llama_cluster": ("cluster_llama", None),
        "placement": ("placement", None), "staged": ("staged", None), "long": ("long", None),
        "holdout": ("holdout_mixed", None), "fp32": ("fp32_small", None), "llama_staged": ("staged_llama", None),
        "eagle_ours": ("eagle_ref", None), "table_qwen": ("table_qwen", None), "loo_qwen": ("loo_qwen", None),
        "table_code": ("table_code", None), "table_llama": ("table_llama", None), "decoy": ("decoy_qwen", None),
        "order1": ("order_s1", None), "order2": ("order_s2", None), "order3": ("order_s3", None),
        "eos": ("eos_qwen", None), "llama_grid": ("grid_llama", None), "m5": ("m5_qwen", None),
        "m5_code": ("m5_code", None), "m5_llama": ("m5_llama", None)}
# Extension 1 replays: stage -> (stage whose finished session it replays, suite). m5_rereplay replays the M5 session of
# an earlier notebook (attached as a dataset) with the per-round draft and tree comparison fixed in c933c3c.
REPLAY = {"m5_replay": ("m5", "m5_qwen"), "m5_code_replay": ("m5_code", "m5_code"),
          "m5_llama_replay": ("m5_llama", "m5_llama"), "m5_rereplay": (None, "m5_qwen")}
MAX_NEW = {"long": 512, "eos": 1024}
INDEPENDENT = ("staged", "long", "audit", "holdout", "fp32", "llama_staged", "table_qwen", "loo_qwen", "table_code",
               "table_llama", "decoy", "order1", "order2", "order3", "eos", "llama_grid")
AUDIT = ("audit",)
EAGLE = ("eagle3",)
TUNE = ("eagle_tune",)
ARCHIVE = "full_eval_results.zip"
# Cluster stages take a finished bundle from an earlier session (or from this output's corpus stage).
BUNDLE_OF = {"code_cluster": ("qwen", "code", "code_corpus"), "llama_cluster": ("llama", "math", "llama_corpus"),
             "holdout": ("qwen", "code", None), "llama_staged": ("llama", "math", None),
             "eagle_ours": ("llama", "math", None), "eagle3": ("llama", "math", None),
             "table_code": ("qwen", "code", None), "table_llama": ("llama", "math", None),
             "llama_grid": ("llama", "math", None), "m5_code": ("qwen", "code", None),
             "m5_code_replay": ("qwen", "code", None), "m5_llama": ("llama", "math", None),
             "m5_llama_replay": ("llama", "math", None)}
GATED = ("eagle_tune", "llama_corpus", "llama_memory", "llama_cluster", "llama_staged", "eagle_ours", "eagle3", "table_llama",
         "llama_grid", "m5_llama", "m5_llama_replay")
MIN_HOURS = 0.75      # do not start a stage with less than this left in the session
WAIT_HOURS = 1.5      # keep waiting for Llama access only while at least this much session time is left
POLL_SECONDS = 600
LLAMA_REPOS = ("meta-llama/Llama-3.1-8B-Instruct", "meta-llama/Llama-3.2-1B-Instruct")


def can_read(repo, token, opener=urlopen):
    """True if the token can download the repository's config.json (gated access granted)."""
    request = Request(f"https://huggingface.co/{repo}/resolve/main/config.json", method="HEAD",
                      headers={"Authorization": f"Bearer {token}"})
    try:
        with opener(request, timeout=30) as response:
            return response.status == 200
    except HTTPError as error:
        if error.code in (401, 403, 404):
            return False
        raise
    except URLError:
        return False


def wait_for_access(token, left_hours, sleep=time.sleep, check=can_read, poll=POLL_SECONDS, max_wait=None,
                    clock=time.monotonic):
    """Poll until every Llama repository is readable; False once fewer than WAIT_HOURS remain in the session or
    after `max_wait` hours of waiting (an idle GPU session still uses Kaggle GPU quota)."""
    start = clock()
    while True:
        missing = [r for r in LLAMA_REPOS if not check(r, token)]
        if not missing:
            print("Llama access granted for", ", ".join(LLAMA_REPOS), flush=True)
            return True
        if left_hours() - poll / 3600 < WAIT_HOURS:
            return False
        if max_wait is not None and (clock() - start + poll) / 3600 > max_wait:
            return False
        print(f"No access yet to {', '.join(missing)}; checking again in {poll // 60} min "
              f"({left_hours():.1f} h left in this session)", flush=True)
        sleep(poll)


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
    if stage in REPLAY:
        result = only(folder, "replay.json")
        return result is not None and bool(json.loads(result.read_bytes()).get("finished"))
    if stage in TUNE:
        result = only(folder, "eagle_tune_results.json")
        return result is not None and bool(json.loads(result.read_bytes()).get("finished"))
    if stage in EAGLE:
        result = only(folder, "eagle3_results.json")
        return result is not None and bool(json.loads(result.read_bytes()).get("finished"))
    if stage in AUDIT:
        result = only(folder, "audit_results.json")
        return result is not None and bool(json.loads(result.read_bytes()).get("finished"))
    if stage in CORPUS:
        return corpus_finished(only(folder, "memory_corpus.zip"))
    return eval_finished(only(folder, "full_eval_results.zip"))


def find_bundle(roots, family, workload):
    """The finished bundle of this family and workload under any of `roots`: a zip of any name holding manifest.json
    and outputs.jsonl, or a folder holding both (Kaggle unpacks zips uploaded to a dataset). An error if there are
    several different ones, None if there is none."""
    from hashlib import sha256

    def read(path):
        if path.is_dir():
            return json.loads((path/"manifest.json").read_bytes()), lambda: (path/"outputs.jsonl").read_bytes()
        with ZipFile(path) as z:
            manifest = json.loads(z.read("manifest.json"))
        return manifest, lambda: ZipFile(path).read("outputs.jsonl")

    found = {}
    for root in roots:
        if root is None or not Path(root).is_dir():
            continue
        candidates = sorted(Path(root).rglob("*.zip")) + sorted(
            m.parent for m in Path(root).rglob("manifest.json") if (m.parent/"outputs.jsonl").is_file())
        for path in candidates:
            try:
                manifest, outputs = read(path)
                if (manifest.get("protocol"), manifest.get("family"), manifest.get("workload")) != \
                        ("memory-bundle-v2", family, workload) or not manifest.get("finished") or manifest.get("smoke"):
                    continue
                found.setdefault(sha256(outputs()).hexdigest(), path)
            except (OSError, KeyError, ValueError, AttributeError):
                continue
    if len(found) > 1:
        raise ValueError(f"Several different {family}/{workload} bundles: {sorted(map(str, found.values()))}")
    return next(iter(found.values()), None)


def find_suite_results(roots, suite):
    """The finished results of `suite` under any of `roots`: a full_eval ZIP of any name, or the folder Kaggle unpacks
    it into (manifest.json, summary.json, rows/). An error if there are several different ones, None if none."""
    found = {}
    for root in roots:
        if root is None or not Path(root).is_dir():
            continue
        for path in sorted(Path(root).rglob("*.zip")):
            try:
                with ZipFile(path) as z:
                    manifest = json.loads(z.read("manifest.json"))
                    finished = json.loads(z.read("summary.json")).get("finished")
            except (OSError, KeyError, ValueError):
                continue
            if manifest.get("suite") == suite and finished:
                found.setdefault(manifest.get("revision"), path)
        for m in sorted(Path(root).rglob("manifest.json")):
            folder = m.parent
            try:
                manifest = json.loads(m.read_bytes())
                finished = json.loads((folder/"summary.json").read_bytes()).get("finished")
            except (OSError, KeyError, ValueError):
                continue
            if manifest.get("suite") == suite and finished and (folder/"rows").is_dir():
                found.setdefault(manifest.get("revision"), folder)
    if len(found) > 1:
        raise ValueError(f"Several different {suite} results: {sorted(map(str, found.values()))}")
    return next(iter(found.values()), None)


def drop_weights(hf_home, owner):
    """Free disk when the queue moves to the other model family (about 18 GB of weights each)."""
    for path in sorted((Path(hf_home)/"hub").glob(f"models--{owner}--*")):
        shutil.rmtree(path, ignore_errors=True)
        print(f"Removed {path.name} from the model cache", flush=True)


def command_for(stage, args, root, prior, scripts):
    remaining = args.hours - (perf_counter() - args.started) / 3600
    if stage in REPLAY:      # Extension 1: a finished session of the suite replayed without P
        source, suite = REPLAY[stage]
        if source is None:
            session = find_suite_results([getattr(args, "bundles", None), args.input], suite)
            if session is None:
                raise RuntimeError(f"{stage} needs the finished {suite} results ZIP of an earlier session "
                                   "(full_eval_results_M5.zip): attach it as a dataset")
        else:
            session = only(stage_dir(root, source), ARCHIVE)
            if not eval_finished(session):
                raise RuntimeError(f"{stage} needs the finished {source} stage")
        cmd = [sys.executable, "-u", str(scripts/"kaggle_full_eval.py"), "--input", args.input,
               "--revision", args.revision, "--suite", suite, "--hours", f"{remaining:.3f}",
               "--output-root", str(stage_dir(root, stage)), "--replay-of", str(session)]
        if stage in BUNDLE_OF:
            family, workload, _ = BUNDLE_OF[stage]
            bundle = find_bundle([getattr(args, "bundles", None)], family, workload)
            if bundle is None:
                raise RuntimeError(f"{stage} needs the {family}/{workload} memory_corpus.zip")
            cmd += ["--bundle", str(bundle)]
        print(f"{stage}: replaying {session}", flush=True)
        return cmd
    if stage in TUNE:
        prompts = find_suite_results([getattr(args, "bundles", None), args.input], "eagle_ref")
        if prompts is None:
            raise RuntimeError("eagle_tune needs the finished eagle_ref results (full_eval_results_200_eagle.zip): "
                               "attach them as a dataset")
        print(f"eagle_tune: prompts {prompts}", flush=True)
        return [sys.executable, "-u", str(scripts/"kaggle_eagle3.py"), "--script", "eagle3_tune.py",
                "--prompts", str(prompts), "--revision", args.revision,
                "--output-root", str(stage_dir(root, stage)), "--hours", f"{remaining:.3f}"]
    if stage in EAGLE:
        prompts = only(stage_dir(root, "eagle_ours"), ARCHIVE)
        bundle = find_bundle([getattr(args, "bundles", None)], "llama", "math")
        if prompts is None or bundle is None:
            raise RuntimeError("eagle3 needs the finished eagle_ours stage and the llama/math bundle")
        return [sys.executable, "-u", str(scripts/"kaggle_eagle3.py"), "--prompts", str(prompts), "--bundle",
                str(bundle), "--revision", args.revision, "--output-root", str(stage_dir(root, stage)),
                "--hours", f"{remaining:.3f}"]
    if stage in AUDIT:
        return [sys.executable, "-u", str(scripts/"kaggle_audit.py"), "--input", args.input, "--revision", args.revision,
                "--output-root", str(stage_dir(root, stage))]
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
               "--revision", args.revision, "--suite", suite, "--max-new", str(MAX_NEW.get(stage, 256)),
               "--hours", f"{remaining:.3f}",
               "--output-root", str(stage_dir(root, stage))]
        if dep:
            bundle = only(stage_dir(root, dep), "memory_corpus.zip")
            if not corpus_finished(bundle):
                raise RuntimeError(f"{stage} needs the finished {dep} bundle")
            cmd += ["--bundle", str(bundle)]
        elif stage in BUNDLE_OF:
            family, workload, corpus_stage = BUNDLE_OF[stage]
            roots = [stage_dir(root, corpus_stage)] if corpus_stage else []
            bundle = find_bundle(roots + [getattr(args, "bundles", None)], family, workload)
            if bundle is None:
                raise RuntimeError(f"{stage} needs a finished {family}/{workload} memory_corpus.zip: attach the earlier "
                                   f"session's output (or a dataset holding the zip) and pass its folder as --bundles")
            print(f"{stage}: bundle {bundle}", flush=True)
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
    parser.add_argument("--bundles", type=Path, help="folder searched for finished memory_corpus.zip bundles")
    parser.add_argument("--max-wait-hours", type=float, help="stop waiting for Llama access after this long")
    args = parser.parse_args()
    args.started = perf_counter()
    stages = expand(args.stages)
    token = os.environ.get("HF_TOKEN")
    if any(s in GATED for s in stages) and not token:
        print("No HF_TOKEN: the Llama stages are skipped. Add the Kaggle secret HF_TOKEN (Add-ons > Secrets), "
              "attach it to this notebook and run again with RESUME.", flush=True)
        stages = [s for s in stages if s not in GATED]
    if "m5_rereplay" in stages and find_suite_results([args.bundles, args.input], "m5_qwen") is None:
        raise SystemExit("m5_rereplay: attach the earlier M5 results (full_eval_results_M5.zip) as a dataset")
    for stage in stages:  # fail before any GPU work if a cluster stage has no bundle
        if stage in BUNDLE_OF and BUNDLE_OF[stage][2] not in stages:
            family, workload, _ = BUNDLE_OF[stage]
            if find_bundle([args.bundles], family, workload) is None:
                raise SystemExit(f"{stage}: no finished {family}/{workload} memory_corpus.zip under {args.bundles}")
    if args.resume is not None and not args.resume.is_dir():
        raise FileNotFoundError(args.resume)
    os.environ.setdefault("HF_HOME", "/tmp/pipeline-hf")
    scripts = Path(__file__).resolve().parent
    root = args.output_root
    print("Stages:", ", ".join(stages), flush=True)
    failed = []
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
        previous = stages[stages.index(stage) - 1] if stages.index(stage) else None
        if previous is not None and (previous in GATED) != (stage in GATED):
            drop_weights(os.environ["HF_HOME"], "Qwen" if stage in GATED else "meta-llama")
        left_hours = lambda: args.hours - (perf_counter() - args.started) / 3600  # noqa: E731
        if stage in GATED and not wait_for_access(token, left_hours, max_wait=args.max_wait_hours):
            print(f"Stopping before {stage}: Llama access is still missing and {left_hours():.2f} h are left. "
                  "Finished stages are saved; run the cell again with RESUME once access is granted.", flush=True)
            return
        left = left_hours()
        if left < MIN_HOURS:
            print(f"Stopping before {stage}: {left:.2f} h left in this session. Save the output and run the cell "
                  "again with RESUME set to it.", flush=True)
            return
        dest.mkdir(parents=True, exist_ok=True)
        cmd = command_for(stage, args, root, prior, scripts)
        print(f"== {stage} ==", flush=True)
        code = subprocess.run(cmd, cwd=scripts.parent).returncode
        if code and stage in INDEPENDENT:   # review stages share nothing: one failure must not cost the others
            print(f"{stage} failed with exit code {code}; see the logs under {dest}. Going on with the next stage.",
                  flush=True)
            failed.append(stage)
            continue
        if code:
            raise SystemExit(f"{stage} failed with exit code {code}; see the logs under {dest}")
        if not done(stage, dest):
            print(f"{stage} paused before finishing. Save the output and run the cell again with RESUME set to "
                  "it.", flush=True)
            return
        (dest/"DONE").write_text("ok\n")
        print(f"{stage}: finished", flush=True)
    if failed:
        raise SystemExit(f"Failed stages: {', '.join(failed)}; the others finished. See their logs under "
                         f"{root/'pipeline'}.")
    print("All selected stages finished:", ", ".join(stages), flush=True)


if __name__ == "__main__":
    main()
