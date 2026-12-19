"""Summary of the cap-512 MT-Bench rerun (P82-P85): speed of every arm, A11 against each arm, the prompt-index effect
(A11 vs A01), cap hits and agreement with AR. Ratios are of total ms per token; 95% intervals resample question IDs
(both turns of a dialogue together), 10,000 times, seed 8127. With --cap256 (the 19/12 checkpoint) it also checks that
turn-1 AR outputs agree with the cap-256 run on their first 256 tokens and reports the same metrics on that run's MT rows."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np


def load_rows(path):
    path = Path(path)
    if path.is_dir():
        return [json.loads(p.read_text()) for p in sorted((path/"rows").glob("*.json"))]
    with ZipFile(path) as z:
        return [json.loads(z.read(n)) for n in sorted(z.namelist()) if n.startswith("rows/")]


def metrics(rows, arms, limit, reps=10000, seed=8127):
    rows = [r for r in rows if r["group"] == "mt"]
    W = {a: np.array([r["runs"][a]["counts"]["wall_ms"] for r in rows], float) for a in arms}
    T = {a: np.array([len(r["runs"][a]["tokens"]) for r in rows], float) for a in arms}
    ids = np.array([r["question_id"] for r in rows])
    uniq = np.unique(ids)
    members = [np.where(ids == u)[0] for u in uniq]
    rng = np.random.default_rng(seed)
    picks = [np.concatenate([members[i] for i in rng.integers(0, len(uniq), len(uniq))]) for _ in range(reps)]

    def L(a, idx=slice(None)):
        return W[a][idx].sum() / T[a][idx].sum()

    def ci(f):
        vals = np.array([f(p) for p in picks])
        return [float(f(slice(None))), *map(float, np.percentile(vals, [2.5, 97.5]))]

    out = dict(rows=len(rows), dialogues=len(uniq), limit=limit, ms_per_token={a: float(L(a)) for a in arms},
               mean_tokens={a: float(T[a].mean()) for a in arms},
               cap_hits={a: int((T[a] >= limit).sum()) for a in arms},
               match_ar={a: int(sum(r["match"][a]["exact"] for r in rows)) for a in arms})
    if "A11" in arms:
        out["a11_vs"] = {b: ci(lambda p, b=b: L(b, p) / L("A11", p)) for b in arms if b != "A11"}
    if {"A11", "A01"} <= set(arms):
        out["prompt_index_ms_reduction_pct"] = ci(lambda p: 100 * (1 - L("A11", p) / L("A01", p)))
        q = {a: np.array([r["runs"][a]["counts"]["draft_forwards"] for r in rows], float) for a in ("A11", "A01")}
        out["prompt_index_q_reduction_pct"] = ci(lambda p: 100 * (1 - q["A11"][p].sum() / q["A01"][p].sum()))
    for turn in (1, 2):
        sel = np.array([r["turn"] == turn for r in rows])
        out[f"turn{turn}"] = {"ms_per_token": {a: float(W[a][sel].sum() / T[a][sel].sum()) for a in arms},
                              "ar_cap_hits": int((T["AR"][sel] >= limit).sum()), "rows": int(sel.sum())}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--cap256", type=Path)
    ap.add_argument("--limit", type=int, default=512)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    rows = load_rows(a.checkpoint)
    arms = sorted(rows[0]["runs"])
    res = dict(cap512=metrics(rows, arms, a.limit))
    if a.cap256:
        old = load_rows(a.cap256)
        res["cap256_same_arms"] = metrics(old, [x for x in arms if x in old[0]["runs"]], 256)
        prev = {r["question_id"]: r["runs"]["AR"]["tokens"] for r in old if r["group"] == "mt" and r["turn"] == 1}
        now = {r["question_id"]: r["runs"]["AR"]["tokens"] for r in rows if r["turn"] == 1}
        same = [qid for qid in now if qid in prev and now[qid][:256] == prev[qid][:256]]
        res["turn1_ar_prefix_agreement"] = dict(compared=len(set(now) & set(prev)), identical_first_256=len(same))
    a.out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1)[:4000])


if __name__ == "__main__":
    main()
