"""Score Extension 1 sessions (docs/MEMORY_E2E_PREDICTIONS.vi.md, P87-P99).

  python scripts/m5_score.py SESSION REPLAY [--out scores.json]
      SESSION: full_eval_results ZIP (or its folder) of an m5_* suite; REPLAY: the replay.json of that session.
      Prints the per-arm table, the cost-rule and memory ratios with paired bootstrap CIs, the replay agreement
      (exact counts, per-round draft/tree identity, totals, memory share r) and the per-prompt direction test.
  python scripts/m5_score.py --hardware T4_SESSION GB10_SESSION
      Per-arm Q/token and verify/token of the same suite on two GPUs (P97).

Every ratio is a ratio of summed ms over summed tokens; CIs resample prompts (10,000 draws, numpy seed 0)."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gb10_forecast import suite_rows  # noqa: E402

FCOST, FMEM, STOP, SMEM, TARGET = ("fixed2_fcost", "fixed2_fcost+mem_all", "fixed2_stop", "fixed2_stop+mem_all",
                                   "target_ar")
DRAWS = 10_000


def per_arm(rows, arm):
    ms = np.array([r["runs"][arm]["counts"]["wall_ms"] for r in rows])
    tok = np.array([len(r["runs"][arm]["tokens"]) for r in rows])
    q = np.array([r["runs"][arm]["counts"].get("draft_forwards", 0) for r in rows])
    v = np.array([r["runs"][arm]["counts"].get("rounds", len(r["runs"][arm]["tokens"])) for r in rows])
    same = sum(r["runs"][arm]["tokens"] == r["runs"][TARGET]["tokens"] for r in rows)
    return dict(ms=ms, tok=tok, q=q, v=v, same=same)


def speed_ratio(a, b, rng):
    """Speed of b relative to a: (ms/token of a) / (ms/token of b), with a paired bootstrap CI."""
    def value(i):
        return (a["ms"][i].sum() / a["tok"][i].sum()) / (b["ms"][i].sum() / b["tok"][i].sum())
    n = len(a["ms"])
    draws = [value(rng.integers(0, n, n)) for _ in range(DRAWS)]
    return dict(ratio=round(float(value(np.arange(n))), 4), ci=[round(float(np.quantile(draws, .025)), 4),
                                                              round(float(np.quantile(draws, .975)), 4)])


def score_session(session, replay):
    manifest, rows = suite_rows(session)
    arms = [a for a in (TARGET, STOP, SMEM, FCOST, FMEM) if a in manifest["arms"]]
    data = {arm: per_arm(rows, arm) for arm in arms}
    table = {arm: dict(ms_per_token=round(float(d["ms"].sum() / d["tok"].sum()), 3),
                       q_per_token=round(float(d["q"].sum() / d["tok"].sum()), 4),
                       verify_per_token=round(float(d["v"].sum() / d["tok"].sum()), 4),
                       same_output_as_target=int(d["same"]), prompts=len(rows)) for arm, d in data.items()}
    rng = np.random.default_rng(0)
    ratios = dict(fcost_vs_stop=speed_ratio(data[STOP], data[FCOST], rng),
                  fcost_mem_vs_stop_mem=speed_ratio(data[SMEM], data[FMEM], rng),
                  memory_gain_fcost=speed_ratio(data[FCOST], data[FMEM], rng),
                  memory_gain_stop=speed_ratio(data[STOP], data[SMEM], rng))
    f, m = data[FCOST], data[FMEM]
    r_real = 1 - (m["q"].sum() / m["tok"].sum()) / (f["q"].sum() / f["tok"].sum())
    q_ms = np.array([row["runs"][FCOST]["counts"].get("draft_ms", 0.) for row in rows]).sum()
    s = float(q_ms / f["ms"].sum()) if q_ms else None
    out = dict(suite=manifest["suite"], revision=manifest["revision"], prompts=len(rows), table=table, ratios=ratios,
               r_real=round(float(r_real), 4), s_fcost=None if s is None else round(s, 4),
               formula=None if s is None else round(1 / (1 - r_real * s), 4))
    if replay is None:
        return out
    rep = json.loads(Path(replay).read_text())
    agree = {}
    for key, per in rep["arms"].items():
        sim_q, real_q = sum(r["sim_q"] for r in per), sum(r["real_q"] for r in per)
        sim_v, real_v = sum(r["sim_rounds"] for r in per), sum(r["real_rounds"] for r in per)
        agree[key] = dict(prompts=len(per), exact_counts=sum(r["sim_q"] == r["real_q"] and
                                                            r["sim_rounds"] == r["real_rounds"] for r in per),
                          same_drafts=sum(bool(r.get("same_drafts")) for r in per),
                          same_trees=sum(bool(r.get("same_trees")) for r in per) if "same_trees" in per[0] else None,
                          q_total=[sim_q, real_q], q_err=round((sim_q - real_q) / real_q, 5),
                          verify_total=[sim_v, real_v], verify_err=round((sim_v - real_v) / real_v, 5))
    out["replay"] = agree
    a, b = {r["prompt"]: r for r in rep["arms"][f"{FCOST}|target"]}, {r["prompt"]: r for r in rep["arms"][f"{FMEM}|target"]}
    sim_tok_a = sum(r["tokens"] for r in a.values())
    sim_tok_b = sum(r["tokens"] for r in b.values())
    r_sim = 1 - (sum(r["sim_q"] for r in b.values()) / sim_tok_b) / (sum(r["sim_q"] for r in a.values()) / sim_tok_a)
    out["r_replay_target"] = round(float(r_sim), 4)
    out["r_error_points"] = round(100 * float(r_sim - r_real), 3)
    real_d, sim_d = [], []
    for row in rows:
        pid = row["prompt"]
        real_d.append(row["runs"][FMEM]["counts"]["draft_forwards"] - row["runs"][FCOST]["counts"]["draft_forwards"])
        sim_d.append(b[pid]["sim_q"] - a[pid]["sim_q"])
    real_d, sim_d = np.sign(real_d).astype(int), np.array(sim_d)
    raw_real = np.array([row["runs"][FMEM]["counts"]["draft_forwards"] - row["runs"][FCOST]["counts"]["draft_forwards"]
                         for row in rows])
    majority = max(int((real_d == c).sum()) for c in (-1, 0, 1))
    out["direction"] = dict(prompts=len(rows), agree=int((real_d == np.sign(sim_d)).sum()), majority_baseline=majority,
                            memory_hurts=int((real_d == 1).sum()),
                            hurts_caught=int(((real_d == 1) & (np.sign(sim_d) == 1)).sum()),
                            pearson=round(float(np.corrcoef(raw_real, sim_d)[0, 1]), 4),
                            mae_q=round(float(np.abs(raw_real - sim_d).mean()), 3))
    return out


def hardware(t4, gb10):
    (m1, rows1), (m2, rows2) = suite_rows(t4), suite_rows(gb10)
    if m1["suite"] != m2["suite"] or [p["id"] for p in m1["prompts"]] != [p["id"] for p in m2["prompts"]]:
        raise ValueError("The two sessions are not the same suite and prompts")
    out = dict(suite=m1["suite"], devices=[m1.get("devices"), m2.get("devices")], arms={})
    for arm in m1["arms"]:
        if arm == TARGET:
            continue
        a, b = per_arm(rows1, arm), per_arm(rows2, arm)
        qa, qb = a["q"].sum() / a["tok"].sum(), b["q"].sum() / b["tok"].sum()
        va, vb = a["v"].sum() / a["tok"].sum(), b["v"].sum() / b["tok"].sum()
        out["arms"][arm] = dict(q_per_token=[round(float(qa), 4), round(float(qb), 4)],
                                q_change=round(float(qb / qa - 1), 4),
                                verify_per_token=[round(float(va), 4), round(float(vb), 4)],
                                verify_change=round(float(vb / va - 1), 4),
                                same_counts=int(sum(x["runs"][arm]["counts"].get("draft_forwards") ==
                                                    y["runs"][arm]["counts"].get("draft_forwards") and
                                                    x["runs"][arm]["counts"].get("rounds") ==
                                                    y["runs"][arm]["counts"].get("rounds")
                                                    for x, y in zip(rows1, rows2))),
                                same_output=int(sum(x["runs"][arm]["tokens"] == y["runs"][arm]["tokens"]
                                                    for x, y in zip(rows1, rows2))))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs=2)
    ap.add_argument("--hardware", action="store_true", help="compare one suite on two GPUs (T4 first, GB10 second)")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    result = hardware(*a.paths) if a.hardware else score_session(a.paths[0], a.paths[1])
    text = json.dumps(result, indent=1)
    print(text)
    if a.out:
        a.out.write_text(text + "\n")


if __name__ == "__main__":
    main()
