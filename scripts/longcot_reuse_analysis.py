"""CPU analysis for the long chain-of-thought suffix-reuse headroom test.

Input: longcot_reuse_traces.zip (or its extracted folder) from scripts/longcot_reuse_traces.py.
Output: longcot_reuse_summary.json, longcot_reuse_report.md, longcot_reuse_runs.csv and
longcot_reuse_analysis.zip in --output. The go/no-go rule is fixed in docs/LONGCOT_REUSE_PROTOCOL.vi.md and
in THRESHOLDS below; it is evaluated on trajectories that do not end in a greedy repetition loop.
"""

import argparse
import csv
import io
import json
from pathlib import Path
from random import Random
from statistics import mean
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZipFile

from longcot_reuse_core import CHUNK, StreamIndex, decide, detect_loop, simulate

THRESHOLDS = dict(reuse=0.15, binds=0.05, policy_gap=0.05, selection=0.10)
BUDGETS = (512, 1024, 2048, 4096, 8192, 16384)
EVICTIONS = ("fifo", "lru", "util", "belady")
SELECTIONS = ("recent", "freq", "credit", "oracle")
ORDER_SEED = "longcot-reuse-orders-v1"


def read_jsonl(raw):
    return [json.loads(line) for line in raw.splitlines() if line.strip()]


def load(path):
    path = Path(path)
    names = ("manifest.json", "traces.jsonl", "drafter.jsonl")
    if path.is_dir():
        raw = {name: (path/name).read_text(encoding="utf-8") for name in names if (path/name).is_file()}
    else:
        with ZipFile(path) as archive:
            raw = {name: archive.read(name).decode("utf-8") for name in names if name in archive.namelist()}
    manifest = json.loads(raw["manifest.json"])
    traces = {r["id"]: r for r in read_jsonl(raw.get("traces.jsonl", ""))}
    drafter = {r["id"]: r for r in read_jsonl(raw.get("drafter.jsonl", ""))}
    return manifest, traces, drafter


def stream_orders(ids, count):
    """Planned order first, then seeded shuffles (memory makes results order dependent)."""
    orders = [list(ids)]
    rng = Random(ORDER_SEED)
    for _ in range(count - 1):
        order = list(ids)
        rng.shuffle(order)
        orders.append(order)
    return orders


def run_order(seqs, q_top1, order, log):
    index = StreamIndex(seqs, order)
    m, rows = {}, []

    def go(name, **kw):
        started = perf_counter()
        result, uses, _ = simulate(index, order, q_top1, **kw)
        rows.append(dict(config=name, **{k: v for k, v in kw.items() if k != "future"},
                         tokens_per_step=result["tokens_per_step"], steps=result["steps"],
                         suffix_win_steps=result["suffix_win_steps"], seconds=round(perf_counter() - started, 1)))
        log(f"  {name}: {result['tokens_per_step']:.4f} tok/step ({rows[-1]['seconds']}s)")
        return result["tokens_per_step"], uses

    m["q_only"], _ = go("q_only", use_q=True, k=0)
    m["suffix_only_own"], _ = go("suffix_only_own", use_q=False, k=4, own=True, budget=0)
    m["suffix_only_all"], _ = go("suffix_only_all", use_q=False, k=4, own=True, budget=None)
    m["hybrid_own_only_k4"], _ = go("hybrid_own_only_k4", use_q=True, k=4, own=True, budget=0)
    m["selection"], m["selection_k1"] = {}, {}
    future = None
    for select in SELECTIONS:
        m["selection"][select], uses = go(f"hybrid_unbounded_{select}_k4", use_q=True, k=4, select=select,
                                          own=True, budget=None)
        if select == "recent":
            future = {c: sorted(t) for c, t in uses.items()}
        m["selection_k1"][select], _ = go(f"hybrid_unbounded_{select}_k1", use_q=True, k=1, select=select,
                                          own=True, budget=None)
    m["hybrid_unbounded_recent_k4"] = m["selection"]["recent"]
    m["capacity"] = {}
    for budget in BUDGETS:
        m["capacity"][budget] = {}
        for evict in EVICTIONS:
            m["capacity"][budget][evict], _ = go(f"hybrid_B{budget}_{evict}_k4", use_q=True, k=4, select="recent",
                                                 own=True, budget=budget, evict=evict,
                                                 future=future if evict == "belady" else None)
    return m, rows


def average(metrics):
    def avg(values):
        if isinstance(values[0], dict):
            return {key: avg([v[key] for v in values]) for key in values[0]}
        return mean(values)
    return avg(metrics)


def describe(manifest, traces, drafter, loops):
    lengths = [len(r["output_tokens"]) for r in traces.values()]
    eos = sum(bool(r.get("hit_eos")) for r in traces.values())
    agree = []
    for i, r in traces.items():
        q = drafter[i]["q_top1"]
        x = r["output_tokens"]
        agree.append(sum(a == b for a, b in zip(q, x)) / max(len(x), 1))
    precision = {}
    for i in traces:
        p = drafter[i].get("precision", "fp16")
        precision[p] = precision.get(p, 0) + 1
    return dict(trajectories=len(traces), tokens=sum(lengths), mean_length=mean(lengths) if lengths else 0,
                max_length=max(lengths, default=0), hit_eos=eos, truncated=len(traces) - eos,
                looped=sum(l["looped"] for l in loops.values()),
                q_top1_agreement=mean(agree) if agree else 0, drafter_precision=precision,
                target=manifest.get("target"), drafter=manifest.get("drafter"), max_new=manifest.get("max_new"))


def report(summary):
    d, s = summary["decision"], summary["data"]
    m = summary["mean_metrics"]
    lines = ["# Long-CoT suffix-reuse headroom: result", "",
             f"Target {s['target']['name']} @ {s['target']['revision'][:12]}, drafter {s['drafter']['name']} "
             f"@ {s['drafter']['revision'][:12]}, max_new {s['max_new']}.",
             f"{s['trajectories']} trajectories, {s['tokens']} output tokens (mean {s['mean_length']:.0f}, "
             f"max {s['max_length']}); EOS reached {s['hit_eos']}, truncated {s['truncated']}; "
             f"ending in a greedy loop {s['looped']} (excluded from replay and the suffix store). "
             f"Q top-1 agreement with the target: {s['q_top1_agreement']:.3f}.", "",
             f"Trajectories with drafter predictions: {s['trajectories']}/{summary['planned']}. "
             f"Usable for replay: {summary['usable']}. Verdict: **{summary['verdict']}**.",
             summary["status_detail"], ""]
    if m is None:
        return "\n".join(lines) + "\n"
    lines += [
             f"Stream orders: {summary['orders']}. Values are committed tokens per verification step "
             "(mean over orders, non-looped trajectories).", "",
             "| Configuration | tok/step |", "|---|---|",
             f"| Q chain only | {m['q_only']:.3f} |",
             f"| Suffix only, own trajectory | {m['suffix_only_own']:.3f} |",
             f"| Suffix only, own + all earlier trajectories | {m['suffix_only_all']:.3f} |",
             f"| Q + suffix, own trajectory only | {m['hybrid_own_only_k4']:.3f} |"]
    for select in SELECTIONS:
        lines.append(f"| Q + suffix, unbounded store, selection `{select}`, k=4 / k=1 | "
                     f"{m['selection'][select]:.3f} / {m['selection_k1'][select]:.3f} |")
    lines += ["", "| Store budget (tokens) | " + " | ".join(EVICTIONS) + " |",
              "|---|" + "---|" * len(EVICTIONS)]
    for budget, row in m["capacity"].items():
        lines.append(f"| {budget} | " + " | ".join(f"{row[e]:.3f}" for e in EVICTIONS) + " |")
    if d is None:
        return "\n".join(lines) + "\n"
    lines += ["", "## Pre-registered decision", "",
              f"- G1 reuse gain (Q + suffix, unbounded, recent, k=4 vs Q only): {d['G1_reuse_gain']:+.3%} "
              f"(needs >= {THRESHOLDS['reuse']:.0%}) -> {'PASS' if d['passed']['G1'] else 'FAIL'}",
              f"- G2a capacity: budgets where the budget binds (>= {THRESHOLDS['binds']:.0%}) and Belady beats FIFO "
              f"by >= {THRESHOLDS['policy_gap']:.0%}: {d['G2a_budgets_passing'] or 'none'} -> "
              f"{'PASS' if d['passed']['G2a'] else 'FAIL'}"]
    for c in d["G2a_capacity"]:
        lines.append(f"  - B={c['budget']}: unbounded/FIFO {c['binds']:+.2%}, Belady/FIFO {c['belady_gap']:+.2%}, "
                     f"best online/FIFO {c['online_gap']:+.2%}")
    lines += [f"- G2b selection gap (oracle vs best heuristic, k=4): {d['G2b_selection_gap']:+.3%} "
              f"(needs >= {THRESHOLDS['selection']:.0%}) -> {'PASS' if d['passed']['G2b'] else 'FAIL'}", "",
              f"**Verdict: {summary['verdict']}** (GO = G1 and (G2a or G2b), with agreement across orders).", "",
              "Per-order decisions: " + ", ".join(('GO' if o['go'] else 'NO-GO') for o in summary["per_order_decision"]),
              "", f"Memory unit: {CHUNK}-token chunks of finished trajectories. The trajectory's own history is always "
              "usable (prompt-lookup style) and is not counted in the budget."]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--orders", type=int, default=4)
    args = parser.parse_args()
    if args.orders < 1:
        parser.error("--orders must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    manifest, traces, drafter = load(args.traces)
    ids = [p["id"] for p in manifest["prompts"] if p["id"] in traces and p["id"] in drafter]
    seqs = {i: traces[i]["output_tokens"] for i in ids}
    q_top1 = {i: drafter[i]["q_top1"] for i in ids}
    for i in ids:
        if len(q_top1[i]) != len(seqs[i]):
            raise ValueError(f"{i}: drafter predictions do not cover the trajectory")
    loops = {i: detect_loop(seqs[i]) for i in ids}
    clean = [i for i in ids if len(seqs[i]) > 1 and not loops[i]["looped"]]
    log = lambda text: print(text, flush=True)
    per_order, rows = [], []
    if len(clean) >= 2:
        for n, order in enumerate(stream_orders(clean, args.orders)):
            log(f"order {n}")
            m, r = run_order(seqs, q_top1, order, log)
            per_order.append(m)
            rows += [dict(order=n, **row) for row in r]
    mean_metrics = average(per_order) if per_order else None
    planned = len(manifest["prompts"])
    decision, per_order_decision = None, []
    if manifest.get("smoke", False):
        verdict, detail = "SMOKE", "Smoke run. The pre-registered decision requires the full run."
    elif not manifest.get("finished", False) or len(ids) != planned:
        verdict, detail = "PARTIAL", "Checkpoint results are provisional until all planned trajectories are ready."
    elif mean_metrics is None:
        verdict, detail = "INCONCLUSIVE", "Fewer than two usable trajectories after filtering."
    elif args.orders != 4:
        verdict, detail = "EXPLORATORY", "The pre-registered decision uses four stream orders."
    else:
        decision = decide(mean_metrics, THRESHOLDS)
        per_order_decision = [decide(m, THRESHOLDS) for m in per_order]
        if len({d["go"] for d in per_order_decision}) != 1:
            decision["mean_go"], decision["go"] = decision["go"], None
            verdict, detail = "INCONCLUSIVE", "The stream orders disagree."
        else:
            verdict = "GO" if decision["go"] else "NO-GO"
            detail = "Decision evaluated on the complete run."
    summary = dict(protocol="longcot-reuse-v1", thresholds=THRESHOLDS, orders=args.orders,
                   planned=planned, usable=len(clean), verdict=verdict, status_detail=detail,
                   data=describe(manifest, {i: traces[i] for i in ids}, drafter, loops),
                   loops={i: loops[i] for i in ids if loops[i]["looped"]},
                   mean_metrics=mean_metrics, per_order=per_order,
                   per_order_decision=per_order_decision, decision=decision)
    text = report(summary)
    (args.output/"longcot_reuse_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    (args.output/"longcot_reuse_report.md").write_text(text, encoding="utf-8")
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=sorted({k for row in rows for k in row}) or ["order", "config"])
    writer.writeheader()
    writer.writerows(rows)
    (args.output/"longcot_reuse_runs.csv").write_text(buffer.getvalue())
    with ZipFile(args.output/"longcot_reuse_analysis.zip", "w", ZIP_DEFLATED) as z:
        for name in ("longcot_reuse_summary.json", "longcot_reuse_report.md", "longcot_reuse_runs.csv"):
            z.write(args.output/name, name)
    print(text, flush=True)


if __name__ == "__main__":
    main()
