"""G2: online-memory scaling and memory selection on recorded drafts (CPU only).

Inputs: the Main results (ZIP or folder), the seed-corpus ZIP, and one or more memory_corpus.zip files from
scripts/memory_corpus.py. For each arm (default fuse_only and fuse_stop) it reports, in Q packets:
  * validation: the production memory must reproduce the logged packets exactly (else the run stops);
  * scaling: the corpus pre-seeded with N extra GSM8K/MATH outputs, N = 0 ... all;
  * cross-domain: the same with every MBPP output added too;
  * selection: per request, the corpus holds only k documents chosen from the extra outputs plus the earlier
    Main outputs, by prompt similarity, at random, or the most recent ones.
Savings are relative to no cross-request memory at all (seeds + own history + rejected suffixes only).

Pre-registered decision (primary arm fuse_only):
  C1 scaling: savings(all) - savings(500) >= 3.0 percentage points (stop if < 1.5);
  C2 selection, full pool: similar-64 keeps >= 80% of the full-pool value and random-64 keeps <= 40%.
GO = C1 and C2.
"""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
from random import Random
import sys
from time import perf_counter
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import memory_replay as mr  # noqa: E402

SIZES = (0, 250, 500, 1000, 2000, None)  # None = every GSM8K/MATH output
KS = (16, 32, 64, 128)
MODES = ("similar", "random", "recent")
SEED = "memory-scaling-analysis-v1"


def read_corpus(paths):
    docs, seen = [], set()
    for path in paths:
        with ZipFile(path) as z:
            for line in z.read("outputs.jsonl").decode().splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                if r["id"] in seen or not r["output_tokens"]:
                    continue
                seen.add(r["id"])
                docs.append(dict(id=r["id"], dataset=r["dataset"], prompt=tuple(r["prompt_tokens"]),
                                 output=tuple(r["output_tokens"])))
    return docs


def signature_fn(prompts, share=0.3):
    """Prompt token set minus template-like tokens present in more than `share` of all prompts."""
    df = Counter()
    for p in prompts:
        df.update(set(p))
    common = {t for t, c in df.items() if c > share * len(prompts)}
    return lambda p: frozenset(set(p) - common)


def jaccard(a, b):
    return len(a & b) / max(1, len(a | b))


def make_select(data, pool, k, mode, sig, seed=SEED):
    """Per-request chooser over pool + earlier Main outputs (each item: (signature, output, order))."""
    rng = Random(f"{seed}:{mode}:{k}")
    base = [(sig(d["prompt"]), d["output"], -1) for d in pool]
    main = [(sig(ex["pre"]), ex["y"], j) for j, ex in enumerate(data)]

    def select(ri):
        items = base + main[:ri]
        if mode == "random":
            return [o for _, o, _ in rng.sample(items, min(k, len(items)))]
        if mode == "recent":
            return [o for _, o, _ in items[-k:]]
        s = sig(data[ri]["pre"])
        ranked = sorted(items, key=lambda e: -jaccard(s, e[0]))
        return [o for _, o, _ in ranked[:k]]
    return select


def percent(none, calls):
    return 100.0 * (none - calls) / none


def analyse_arm(manifest, data, seeds, corpus, arm, quick, log):
    limit = manifest["settings"][arm]["draft_limit"]
    run = lambda **kw: mr.replay(manifest, data, seeds, draft_limit=limit, **kw)  # noqa: E731
    logged = mr.logged_packets(data)
    production = run(validate_rounds=True)
    if production != logged:
        raise AssertionError(f"{arm}: replay {production} != logged {logged}")
    none = run(cross=False)
    log(f"{arm}: production {production} (matches log), no cross-request memory {none}")
    mathgsm = [d for d in corpus if d["dataset"] != "mbpp"]
    mbpp = [d for d in corpus if d["dataset"] == "mbpp"]
    Random(SEED).shuffle(mathgsm)
    sizes = [s for s in ((0, 500, None) if quick else SIZES) if s is None or s < len(mathgsm)]
    scaling = []
    for size in sizes:
        docs = mathgsm if size is None else mathgsm[:size]
        calls = run(extra_docs=[d["output"] for d in docs])
        scaling.append(dict(extra=len(docs), calls=calls, saving=percent(none, calls)))
        log(f"  scaling +{len(docs)} docs: {calls} packets, saving {scaling[-1]['saving']:.2f}%")
    cross_domain = None
    if mbpp:
        calls = run(extra_docs=[d["output"] for d in mathgsm + mbpp])
        cross_domain = dict(extra=len(mathgsm) + len(mbpp), calls=calls, saving=percent(none, calls))
        log(f"  + all MBPP ({len(mbpp)}): {calls} packets, saving {cross_domain['saving']:.2f}%")
    sig = signature_fn([d["prompt"] for d in corpus] + [ex["pre"] for ex in data])
    full_saving = scaling[-1]["saving"]
    selection = []
    for k in ((32, 64) if quick else KS):
        for mode in MODES:
            calls = run(select=make_select(data, mathgsm, k, mode, sig))
            s = percent(none, calls)
            selection.append(dict(k=k, mode=mode, pool="math+gsm", calls=calls, saving=s,
                                  share=s / full_saving if full_saving > 0 else None))
            log(f"  select {mode}-{k}: {calls} packets, saving {s:.2f}% ({selection[-1]['share']:.0%} of full)")
        if mbpp:
            calls = run(select=make_select(data, mathgsm + mbpp, k, "similar", sig))
            s = percent(none, calls)
            selection.append(dict(k=k, mode="similar", pool="math+gsm+mbpp", calls=calls, saving=s,
                                  share=s / full_saving if full_saving > 0 else None))
            log(f"  select similar-{k} (pool with MBPP): {calls} packets, saving {s:.2f}%")
    xs = [math.log(r["extra"] + 100) for r in scaling]
    ys = [r["saving"] for r in scaling]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / max(1e-9, sum((x - mx) ** 2 for x in xs))
    at = {r["extra"]: r["saving"] for r in scaling}
    c1_gain = full_saving - at.get(500, at.get(min(at, key=lambda n: abs(n - 500))))
    pick = {(r["k"], r["mode"]): r for r in selection if r["pool"] == "math+gsm"}
    sim64, rnd64 = pick.get((64, "similar")), pick.get((64, "random"))
    if len(mathgsm) < 1000:
        c1 = "inconclusive (corpus under 1,000 documents)"
    else:
        c1 = "pass" if c1_gain >= 3.0 else ("stop" if c1_gain < 1.5 else "inconclusive")
    c2 = "pass" if sim64 and rnd64 and sim64["share"] >= 0.8 and rnd64["share"] <= 0.4 else "fail"
    return dict(arm=arm, logged=logged, production=production, none=none, scaling=scaling,
                cross_domain=cross_domain, selection=selection, slope_per_ln=slope, c1_gain=c1_gain,
                c1=c1, c2=c2, corpus=dict(mathgsm=len(mathgsm), mbpp=len(mbpp)))


def report(results, verdict):
    lines = ["# G2: online-memory scaling and selection (exact replay)", "",
             f"Verdict (primary arm fuse_only): **{verdict}**", ""]
    for r in results:
        lines += [f"## {r['arm']}", "",
                  f"Logged packets {r['logged']} = replay {r['production']}; no cross-request memory {r['none']}.",
                  f"Corpus: {r['corpus']['mathgsm']} GSM8K/MATH + {r['corpus']['mbpp']} MBPP outputs.", "",
                  "| Extra documents | Q packets | Saving vs no cross memory |", "| --- | --- | --- |"]
        lines += [f"| {s['extra']} | {s['calls']} | {s['saving']:.2f}% |" for s in r["scaling"]]
        if r["cross_domain"]:
            c = r["cross_domain"]
            lines += [f"| {c['extra']} (+ MBPP) | {c['calls']} | {c['saving']:.2f}% |"]
        lines += ["", f"Slope: {r['slope_per_ln']:.2f} points per e-fold of corpus size. "
                  f"C1 gain (all - 500): {r['c1_gain']:.2f} points -> {r['c1']}.", "",
                  "| k | Mode | Pool | Q packets | Saving | Share of full |", "| --- | --- | --- | --- | --- | --- |"]
        lines += [f"| {s['k']} | {s['mode']} | {s['pool']} | {s['calls']} | {s['saving']:.2f}% | "
                  f"{s['share']:.0%} |" for s in r["selection"]]
        lines += ["", f"C2: {r['c2']}.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--main", type=Path, required=True, help="main_200_run_a_results.zip or its folder")
    parser.add_argument("--seed-corpus", type=Path, required=True, help="retrieval_alignment_kaggle_input.zip")
    parser.add_argument("--corpus", type=Path, nargs="+", required=True, help="memory_corpus.zip file(s)")
    parser.add_argument("--arms", nargs="+", default=["fuse_only", "fuse_stop"])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--quick", action="store_true", help="fewer corpus sizes and k values")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    logf = (args.output/"memory_scaling.log").open("w", encoding="utf-8")

    def log(msg):
        line = f"[{perf_counter() - started:7.0f}s] {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    seeds = mr.seed_documents(args.seed_corpus)
    corpus = read_corpus(args.corpus)
    results = []
    for arm in args.arms:
        manifest, data = mr.load_run(args.main, arm)
        main_ids = {ex["id"] for ex in data}
        corpus_arm = [d for d in corpus if d["id"] not in main_ids]
        results.append(analyse_arm(manifest, data, seeds, corpus_arm, arm, args.quick, log))
        (args.output/"memory_scaling.json").write_text(json.dumps(results, indent=1))
    primary = next((r for r in results if r["arm"] == "fuse_only"), results[0])
    verdict = "GO" if primary["c1"] == "pass" and primary["c2"] == "pass" else (
        "STOP" if primary["c1"] == "stop" else "NO-GO")
    (args.output/"memory_scaling.json").write_text(json.dumps(dict(verdict=verdict, arms=results), indent=1))
    (args.output/"MEMORY_SCALING_REPORT.md").write_text(report(results, verdict), encoding="utf-8")
    log(f"verdict {verdict}")


if __name__ == "__main__":
    main()
