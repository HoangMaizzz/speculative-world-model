"""Two checks asked for by the experiment script of 27/12/2026, on the fixed-horizon logs (CPU replay, no model).

1. Order of tokens with equal counts when a candidate list is cut to 16 or 8. The original code keeps first the token that reached the
   count first; the engine of every GPU run (scripts/mimir_tree.hpp) keeps the most recent one. Both orders are replayed.
2. The bound N <= R + sum of L/b over the calls that do not end a draft, for every prompt. N: drafter calls. R: drafts.
   b = log(W / mass) when the tree has W nodes, else log(10000). L: the call's log losses, each cut at b, summed.

usage: PYTHONPATH=scripts:src python experiments/mimir_check_2026_12_27/check.py WORK_DIR      (writes summary.json beside this file)"""
import csv
import json
from math import log
from pathlib import Path
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LOGS = ROOT/"experiments/recall_2026_12_24"
ORDER = "return recent ? a.stamp > b.stamp : a.stamp < b.stamp;"
VOCAB = dict(math=151936, code=151936, llama=128256)


def build(work, name, header):
    folder = work/name
    folder.mkdir(parents=True, exist_ok=True)
    (folder/"mimir_tree.hpp").write_text(header)
    (folder/"replay.cpp").write_text((LOGS/"recall_replay.cpp").read_text().replace("../../scripts/mimir_tree.hpp", "mimir_tree.hpp"))
    subprocess.run(["g++", "-O3", "-march=native", "-std=c++17", str(folder/"replay.cpp"), "-o", str(folder/"replay")], check=True)


def bound(path):
    calls, rhs, drafts = {}, {}, 0
    for c in map(json.loads, open(path)):
        p = c["prompt"]
        calls[p] = calls.get(p, 0) + 1
        if c["ends_draft"]:
            drafts, term = drafts + 1, 1.
        else:
            b = log(c["width"] / c["mass"]) if c["nodes"] == c["width"] else log(1e4)
            term = sum(min(x, b) for x in c["losses"]) / b
        rhs[p] = rhs.get(p, 0.) + term
    return dict(N=sum(calls.values()), R=drafts, right_side=round(sum(rhs.values()), 1), over_N=round(sum(rhs.values()) / sum(calls.values()), 3),
                prompts=len(calls), violations=sum(calls[p] > rhs[p] + 1e-9 for p in calls))


def main():
    work = Path(sys.argv[1]).resolve()
    subprocess.run([sys.executable, str(LOGS/"export_logs.py"), str(work)], check=True, stdout=subprocess.DEVNULL)
    header = (ROOT/"scripts/mimir_tree.hpp").read_text()
    assert header.count(ORDER) == 1
    build(work, "engine", header)
    build(work, "original", header.replace(ORDER, "return a.stamp < b.stamp;"))
    out, rng = dict(tie_order={}, bound={}), np.random.default_rng(0)
    for data, vocab in VOCAB.items():
        group = np.array([p["group"] for p in json.loads((work/f"{data}.prompts.json").read_text())])
        for width in (32, 64):
            n = {}
            for name in ("engine", "original"):
                prefix = work/f"{name}_{data}_{width}"
                subprocess.run([str(work/name/"replay"), str(work/f"{data}.txt"), str(prefix), "policy=recall", f"width={width}", "calls=1", f"vocab={vocab}"], check=True)
                n[name] = np.array([int(r["calls"]) for r in csv.DictReader(open(f"{prefix}.csv"))])
                out["bound"][f"{name} {data} {width}"] = bound(f"{prefix}.calls.jsonl")
            a, b = n["engine"], n["original"]
            draw = np.concatenate([rng.choice(np.flatnonzero(group == g), (10_000, (group == g).sum())) for g in np.unique(group)], 1)
            ci = np.percentile(100 * (b[draw].sum(1) / a[draw].sum(1) - 1), [2.5, 97.5])
            out["tie_order"][f"{data} {width}"] = dict(engine=int(a.sum()), original=int(b.sum()), original_over_engine_pct=round(100 * (b.sum() / a.sum() - 1), 3),
                                                       ci95=[round(float(x), 3) for x in ci])
    (HERE/"summary.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
