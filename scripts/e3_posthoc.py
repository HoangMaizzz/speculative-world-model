"""Post hoc checks of E3 (not registered): is the skip baseline weak, and how much of P104 is the hedge?
usage: e3_posthoc.py e3_results.zip OUT.json

Skip bound: for every round of S01 that ran Q and had a copy to offer, compare the round as run with sending the copy
instead, using the arm's mean cost per Q packet and per P call and the text P actually wrote. "oracle" picks per round
with perfect knowledge of how much of the copy P would accept. Later rounds are not re-run, so this is an estimate."""

import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

import e3_core as C
import e3_placement as P
from e3_score import ARMS
from retrieval_alignment_core import longest_prefix


def ratio(rows, slow, fast, seed=20261223):
    a = np.array([[r["runs"][x]["counts"]["wall_ms"] for x in (slow, fast)] + [len(r["runs"][x]["tokens"]) for x in (slow, fast)]
                  for r in rows], float)
    boot = np.random.default_rng(seed).multinomial(len(a), [1/len(a)]*len(a), 10_000) @ a

    def f(t):
        return t[..., 0] / t[..., 2] / (t[..., 1] / t[..., 3])
    return [round(float(v), 3) for v in (f(a.sum(0)), *np.percentile(f(boot), [2.5, 97.5]))]


def per_token(run):
    return run["counts"]["wall_ms"] / len(run["tokens"])


def skip_bound(rows, prompts, copies):
    rec = []
    for r in rows:
        run, stats = r["runs"]["S01"], r["state"]["S01"]["copies"]
        prefix, local = tuple(prompts[r["id"]]), C.CopyIndex()
        local.extend(prefix)
        for x in run["rounds"]:
            options = []
            for kind, index in (("local", local), ("store", copies)):
                found = index.find(prefix[-C.COPY:])
                if found and found[1]:
                    total, n = stats[f"{kind}{C.bucket(found[0])}"]
                    options.append((total / n, longest_prefix(found[1], run["tokens"][x["offset"]:])))
            best = max(options, default=(-1., 0))
            rec.append((len(x["emitted"]), x["q_packets"], best[0], best[1], max((o[1] for o in options), default=0), x["skipped"]))
            local.extend(x["emitted"])
            prefix += tuple(x["emitted"])
    a = np.array(rec, float)
    total = {k: sum(r["runs"]["S01"]["counts"][k] for r in rows) for k in ("verify_ms", "rounds", "draft_ms", "draft_forwards")}
    call, packet = total["verify_ms"] / total["rounds"], total["draft_ms"] / total["draft_forwards"]
    tokens, cost, can = a[:, 0], a[:, 1] * packet + call, (a[:, 5] == 0) & (a[:, 2] >= 0)
    rate = tokens.sum() / cost.sum()

    def gain(pick, copied):
        return round(float(100 * (np.where(pick, copied + 1, tokens).sum() / np.where(pick, call, cost).sum() / rate - 1)), 2)
    out = dict(rounds=len(a), skipped=int(a[:, 5].sum()), tokens_per_skipped_round=round(float(tokens[a[:, 5] == 1].mean()), 2),
               share_of_rounds_with_a_copy=round(float((a[:, 2] >= 0).mean()), 3),
               speed_change_pct_if_skipping_more={f"kappa {k:g}": gain(can & ((a[:, 2] + 1) / call >= k * rate), a[:, 3])
                                                  for k in (1., .7, .5, 0.)})
    level = rate
    for _ in range(50):
        pick = can & (a[:, 4] + 1 - level*call > tokens - level*cost)
        level = np.where(pick, a[:, 4] + 1, tokens).sum() / np.where(pick, call, cost).sum()
    return out | dict(oracle_speed_change_pct=round(float(100*(level/rate - 1)), 2), oracle_extra_skips=round(float(pick.mean()), 3))


def main(source, target):
    with ZipFile(source) as z:
        rows = {w: [json.loads(z.read(n)) for n in sorted(z.namelist()) if n.startswith(f"{w}_eval/")] for w in ("math", "sum")}
    data, seeds, corpus, _, _ = P.workloads()
    _, copies = P.stores(seeds, corpus)
    out = {}
    for w, rs in rows.items():
        same = [r for r in rs if not r["differs"]]
        pairs = (("01", "11"), ("S01", "S11"), ("01", "10"), ("S01", "M"))
        parts = {}
        for arm in ARMS[1:]:
            c, n = [r["runs"][arm]["counts"] for r in rs], sum(len(r["runs"][arm]["tokens"]) for r in rs)
            g = {k: sum(x.get(k, 0) for x in c) for k in ("draft_ms", "verify_ms", "prefill_ms", "rounds", "draft_tokens", "p_branch_wins")}
            parts[arm] = dict(q_ms=round(g["draft_ms"]/n, 2), p_ms=round(g["verify_ms"]/n, 2), prefill_ms=round(g["prefill_ms"]/n, 2),
                              tokens_per_round=round(n/g["rounds"], 2), draft_length=round(g["draft_tokens"]/g["rounds"], 2),
                              side_node_wins_per_round=round(g["p_branch_wins"]/g["rounds"], 3))
        out[w] = dict(faster_on_prompts={f"{b} vs {a}": [sum(per_token(r["runs"][b]) < per_token(r["runs"][a]) for r in rs), len(rs)]
                                         for a, b in pairs},
                      prompts_where_every_arm_equals_AR=len(same),
                      on_those_prompts={f"{a}/{b}": ratio(same, a, b) for a, b in pairs[:2]},
                      hedge={f"{a}/M": ratio(rs, a, "M") for a in ("10", "11", "S11", "01")},
                      time_per_token=parts, skip_bound=skip_bound(rs, dict(data[w][1]), copies))
    Path(target).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({w: {k: v for k, v in x.items() if k != "time_per_token"} for w, x in out.items()}, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
