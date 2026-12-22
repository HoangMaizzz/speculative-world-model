"""Score the GB10 predictions P43-P47 and P55-P57 (docs/MEMORY_E2E_PREDICTIONS.vi.md) from the E2E results.

Rules as registered (17/12 and the 19/12 procedure): P45, P46, P56 against the locked forecast (gb10_forecast.json) on
prompts 21-200 (the calibration used 1-20); P43 on all 200 prompts against the T4 session of the same suite; timing
predictions are void for a stage whose monitor.csv shows another GPU process in more than 10% of samples.
Ratios are ratios of summed time over summed tokens; 95% CIs by a paired bootstrap over prompts (2000 draws, seed 0).
"""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gb10_forecast import eagle_rows, suite_rows, totals  # noqa: E402

B, SEED, SKIP = 2000, 0, 20


def per_prompt(rows, arm, key="wall_ms"):
    t = np.array([totals([r], arm)[key] for r in rows], float)
    n = np.array([totals([r], arm)["tokens"] for r in rows], float)
    return t, n


def boot_ratio(num, den, idx_draws):
    """Ratio of per-token times (num arm slower -> ratio > 1): (sum num_t / sum num_n) / (sum den_t / sum den_n)."""
    (nt, nn), (dt, dn) = num, den
    point = (nt.sum() / nn.sum()) / (dt.sum() / dn.sum())
    draws = (nt[idx_draws].sum(1) / nn[idx_draws].sum(1)) / (dt[idx_draws].sum(1) / dn[idx_draws].sum(1))
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return dict(point=float(point), lo=float(lo), hi=float(hi))


def draws_for(n):
    return np.random.default_rng(SEED).integers(0, n, size=(B, n))


def monitor_share(path):
    if not Path(path).exists():
        return None
    rows = list(csv.DictReader(open(path)))
    bad = [r for r in rows if r["foreign_gpu_procs"] and not r["foreign_gpu_procs"].startswith("nvidia-smi failed")]
    return dict(samples=len(rows), foreign=len(bad), share=len(bad) / max(1, len(rows)))


def counts(rows, arm):
    t = totals(rows, arm)
    return dict(q_per_token=t.get("draft_forwards", 0) / t["tokens"], verify_per_token=t.get("rounds", 0) / t["tokens"],
                tokens=t["tokens"])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--e2e", type=Path, required=True, help="unpacked gb10_e2e_results folder")
    ap.add_argument("--forecast", type=Path, required=True)
    ap.add_argument("--t4-table", type=Path, required=True)
    ap.add_argument("--t4-eagle-ref", type=Path, required=True)
    ap.add_argument("--t4-eagle3", type=Path, required=True)
    ap.add_argument("--extra", type=Path, help="unpacked gb10_extra_results folder (table_llama, table_code)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    fc = json.loads(a.forecast.read_text())
    res = dict(monitor={s: monitor_share(a.e2e/s/"monitor.csv") for s in ("table_qwen", "eagle_ref", "eagle3", "eagle_tune")})

    man, g_all = suite_rows(a.e2e/"table_qwen")
    _, t_all = suite_rows(a.t4_table)
    arms = man["arms"]
    g, gi = g_all[SKIP:], draws_for(len(g_all) - SKIP)
    # P43: counts per token, all 200 prompts, every arm that logs them
    p43 = {}
    for arm in arms:
        cg, ct = counts(g_all, arm), counts(t_all, arm)
        rel = {k: (cg[k] / ct[k] - 1 if ct[k] else None) for k in ("q_per_token", "verify_per_token")}
        p43[arm] = dict(gb10=cg, t4=ct, rel=rel, drafter=ct["q_per_token"] > 0)
    worst = max(abs(v) for d in p43.values() if d["drafter"] for v in d["rel"].values() if v is not None)
    ref_g = {r["prompt"]: r["runs"]["target_ar"]["tokens"] for r in g_all}
    ref_t = {r["prompt"]: r["runs"]["target_ar"]["tokens"] for r in t_all}
    exact = {arm: sum(r["runs"][arm]["tokens"] == ref_g[r["prompt"]] for r in g_all) for arm in arms}
    res["p43"] = dict(arms=p43, worst_drafter_rel=worst, holds=worst <= 0.03, exact_vs_gb10_target=exact,
                      target_gb10_vs_t4_identical=sum(ref_g[k] == ref_t.get(k) for k in ref_g), prompts=len(g_all))
    # P44: drafter share of fixed2_stop
    tb = totals(g, "fixed2_stop")
    s = tb["draft_ms"] / tb["wall_ms"]
    res["p44"] = dict(s_gb10=s, s_gb10_all200=totals(g_all, "fixed2_stop")["draft_ms"] / totals(g_all, "fixed2_stop")["wall_ms"],
                      s_t4=totals(t_all, "fixed2_stop")["draft_ms"] / totals(t_all, "fixed2_stop")["wall_ms"], holds=s < 0.60)
    # P45: memory gain vs locked forecast
    gain = boot_ratio(per_prompt(g, "fixed2_stop"), per_prompt(g, "fixed2_stop+mem_all"), gi)
    f45 = fc["p45"]["forecast_gain"]
    r_g = 1 - counts(g, "fixed2_stop+mem_all")["q_per_token"] / counts(g, "fixed2_stop")["q_per_token"]
    res["p45"] = dict(measured=gain, forecast=f45, error_points=100 * (f45 - gain["point"]), r_gb10=r_g,
                      formula_with_e2e_s=1 / (1 - fc["p45"]["r_t4"] * s),
                      holds=abs(100 * (f45 - gain["point"])) <= 2 and gain["lo"] >= 1.03)
    # P46: every arm's speed vs target vs forecast
    tgt = per_prompt(g, "target_ar")
    p46 = {}
    for arm in arms:
        sp = boot_ratio(tgt, per_prompt(g, arm), gi)
        f = fc["p46_table_qwen"][arm]["forecast_speed_vs_target"]
        p46[arm] = dict(measured=sp, forecast=f, rel_error=f / sp["point"] - 1,
                        ms_per_token=totals(g, arm)["wall_ms"] / totals(g, arm)["tokens"])
    res["p46"] = dict(arms=p46, worst=max(abs(v["rel_error"]) for v in p46.values()))
    res["p46"]["holds"] = res["p46"]["worst"] <= 0.10
    # P47: method vs chain_store+mem_frozen
    p47 = boot_ratio(per_prompt(g, "chain_store+mem_frozen"), per_prompt(g, "fixed2_stop+mem_all"), gi)
    res["p47"] = dict(measured=p47, measured_all200=boot_ratio(per_prompt(g_all, "chain_store+mem_frozen"),
                      per_prompt(g_all, "fixed2_stop+mem_all"), draws_for(len(g_all))), holds=p47["lo"] >= 1.30)

    # EAGLE side
    _, er_all = suite_rows(a.e2e/"eagle_ref")
    ea_all = eagle_rows(a.e2e/"eagle3")
    t4e = eagle_rows(a.t4_eagle3)
    by = {r["prompt"]: r for r in ea_all}
    order = [r["prompt"] for r in er_all if r["prompt"] in by]
    er = {r["prompt"]: r for r in er_all}
    eval_ids = order[SKIP:]
    ei = draws_for(len(eval_ids))
    R_rows = [er[k] for k in eval_ids]
    E_rows = [by[k] for k in eval_ids]

    def tpr(rows):
        t = totals(rows, "eagle3")
        return t["accepted"] / t["rounds"], t["head_calls"] / t["rounds"]
    g_tpr, g_hpr = tpr(ea_all)
    t_tpr, t_hpr = tpr(t4e)
    res["p55"] = dict(tokens_per_round_gb10=g_tpr, tokens_per_round_t4=t_tpr, rel=g_tpr / t_tpr - 1,
                      head_calls_per_round_gb10=g_hpr, head_calls_per_round_t4=t_hpr,
                      holds=abs(g_tpr / t_tpr - 1) <= 0.03 and abs(g_hpr / t_hpr - 1) <= 0.01)  # head forwards per round: same within 1%
    m = boot_ratio(per_prompt(R_rows, "target_ar"), per_prompt(R_rows, "fixed2_stop+mem_all"), ei)
    e = boot_ratio(per_prompt(E_rows, "naive"), per_prompt(E_rows, "eagle3"), ei)
    # R = method speedup / EAGLE-3 speedup, bootstrapped jointly over the same prompts
    def comp(rows, arm):
        return per_prompt(rows, arm)
    (at, an), (mt, mn) = comp(R_rows, "target_ar"), comp(R_rows, "fixed2_stop+mem_all")
    (nt, nn), (et, en) = comp(E_rows, "naive"), comp(E_rows, "eagle3")

    def R_of(ix):
        sm = (at[ix].sum(-1) / an[ix].sum(-1)) / (mt[ix].sum(-1) / mn[ix].sum(-1))
        se = (nt[ix].sum(-1) / nn[ix].sum(-1)) / (et[ix].sum(-1) / en[ix].sum(-1))
        return sm / se
    Rp = float(R_of(np.arange(len(eval_ids))))
    Rd = R_of(ei)
    R = dict(point=Rp, lo=float(np.percentile(Rd, 2.5)), hi=float(np.percentile(Rd, 97.5)))
    f56 = fc["p56"]["forecast"]
    err = dict(method=f56["method"] / m["point"] - 1, eagle3=f56["eagle3"] / e["point"] - 1, ratio=f56["ratio"] / Rp - 1)
    res["p56"] = dict(method=m, eagle3=e, R=R, forecast=f56, rel_error=err, holds=max(abs(v) for v in err.values()) <= 0.08)
    res["p57"] = dict(R=R, holds=R["lo"] >= 1.10 and R["hi"] <= 1.40)
    mem = boot_ratio(per_prompt(E_rows, "eagle3"), per_prompt(E_rows, "eagle3_mem"), ei)
    res["eagle3_mem_vs_eagle3"] = mem
    for name in ("table_llama", "table_code"):   # optional extra phase: report only, no prediction
        folder = (a.extra or a.e2e)/name
        if (folder/"full_eval_results.zip").exists():
            xm, xr = suite_rows(folder)
            tgt_x = per_prompt(xr, "target_ar")
            xi = draws_for(len(xr))
            res[name] = dict(monitor=monitor_share(folder/"monitor.csv"), prompts=len(xr),
                             speed_vs_target={arm: boot_ratio(tgt_x, per_prompt(xr, arm), xi) for arm in xm["arms"]},
                             counts={arm: counts(xr, arm) for arm in xm["arms"]})
    tune = a.e2e/"eagle_tune"/"eagle_tune_results.json"
    if tune.exists():
        res["eagle_tune"] = json.loads(tune.read_text()).get("summary")
    text = json.dumps(res, indent=1, sort_keys=True, default=float)
    a.out.write_text(text)
    for k in ("p43", "p44", "p45", "p46", "p47", "p55", "p56", "p57"):
        print(k, "holds" if res[k]["holds"] else "FAILS")


if __name__ == "__main__":
    main()
