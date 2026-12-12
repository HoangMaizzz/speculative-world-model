"""Turn full_eval_results.zip into the evaluation report: tables, paired CIs, correctness and cost fits.

Usage: python scripts/full_eval_report.py full_eval_results.zip [--output DIR]
Writes full_eval_report.md plus CSV/JSON tables into DIR/full_eval_analysis.zip and prints the report.
All speedups are ratios of total wall time over the same prompts (not means of per-prompt ratios)."""

import argparse
from collections import Counter
import csv
import io
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from benchmark_full_eval import (BASE, DRAFTER_BASES, DRAFTERS, DRAFTER_SUITES, METHOD, REFERENCE, SUITES, TAU_STATIC,
                                 TAU_SUITE)

DOMAINS = ("math500", "gsm8k")
LABELS = {
    "target_ar": "Target-only greedy P", "vanilla_sd": "Vanilla AR-AR SD (Q 16 tokens, no retrieval)",
    "ouro4_reset": "Ouroboros γ=4, pool reset", "ouro4_hist": "Ouroboros γ=4, history reuse",
    "w32_backoff": "W32 + Soft Backoff", "fuse_only": "W32 + KV fuse", "fuse_len8": "fuse + draft cố định 8",
    "fuse_static": "fuse + ngưỡng hazard cố định (SpecDec++)", "fuse_qconf": "fuse + ngưỡng confidence Q",
    "fuse_stop": "fuse + dừng theo chi phí", "fixed2": "lane fixed2, không dừng",
    "roots_stop": "runner-up roots + dừng", "fixed2_stop": "lane fixed2 + dừng (method)",
    "fixed2_qconf": "lane fixed2 + ngưỡng confidence Q", "top4_budgeted_stop": "top4_budgeted + dừng (best cũ)",
    "fuse_adaedl": "fuse + AdaEDL (entropy, λ thích nghi)", "hf_assisted": "HF assisted generation (Q, 20 token, conf 0.4)",
    "hf_pld": "HF prompt lookup decoding (10 token)", "suffix_decoding": "SuffixDecoding (ArcticInference, tree)",
    "token_recycling": "Token Recycling (port, template 2.2.2)", "rest": "REST (port, datastore GSM8K+MATH train)"}
STOP_RULES = ("fuse_only", "fuse_len8", "fuse_static", "fuse_qconf", "fuse_stop")
RELATED_TABLE = ("w32_backoff", "hf_assisted", "hf_pld", "suffix_decoding", "token_recycling", "rest", "fuse_adaedl",
                 "fuse_stop", "fixed2_stop")
HEDGING = ("fuse_stop", "roots_stop", "fixed2", "fixed2_stop", "fixed2_qconf", "top4_budgeted_stop")


def load(path):
    with ZipFile(path) as archive:
        manifest = json.load(archive.open("manifest.json"))
        names = sorted(n for n in archive.namelist() if n.startswith("rows/"))
        rows = [json.load(archive.open(n)) for n in names]
    return manifest, rows


def walls(rows, arm):
    return np.array([r["runs"][arm]["counts"]["wall_ms"] for r in rows], dtype=float)


def ratio_ci(rows, base, arm, draws=2000, block=10, seed=925):
    """Speedup of `arm` over `base` = total base wall / total arm wall, with two 95% intervals:
    bootstrap over prompts stratified by domain, and a moving-block bootstrap over prompt positions
    (online corpora make neighbouring prompts dependent)."""
    if not rows:
        return None
    a, b = walls(rows, base), walls(rows, arm)
    rng = np.random.default_rng(seed)
    strat = np.zeros((draws, 2))
    for d in DOMAINS:
        idx = np.array([i for i, r in enumerate(rows) if r["dataset"] == d])
        if len(idx):
            pick = idx[rng.integers(len(idx), size=(draws, len(idx)))]
            strat += np.stack([a[pick].sum(1), b[pick].sum(1)], 1)
    n = len(rows)
    blocks = max(1, int(np.ceil(n / block)))
    starts = rng.integers(max(1, n - block + 1), size=(draws, blocks))
    pick = (starts[..., None] + np.arange(block)).reshape(draws, -1)[:, :n] % n
    blocked = np.stack([a[pick].sum(1), b[pick].sum(1)], 1)
    q = lambda x: np.quantile(x[:, 0] / x[:, 1], [.025, .975]).round(4).tolist()
    wins = int((b < a).sum())
    return dict(n=n, speedup=round(float(a.sum() / b.sum()), 4), ci95=q(strat), ci95_block=q(blocked),
                prompt_wins=wins)


def arm_table(rows, arms):
    table = {}
    for arm in arms:
        c, tokens = Counter(), 0
        for r in rows:
            run = r["runs"][arm]
            c.update({k: v for k, v in run["counts"].items() if isinstance(v, (int, float)) and not k.startswith("peak_")})
            tokens += len(run["tokens"])
        q_calls = c["draft_forwards"] + c["q_fill_calls"]
        rounds = max(c["rounds"], 1)
        table[arm] = dict(
            tokens=tokens, wall_s=round(c["wall_ms"] / 1000, 2), tok_per_s=round(1000 * tokens / c["wall_ms"], 3),
            decode_tok_per_s=round(1000 * tokens / (c["wall_ms"] - c["prefill_ms"]), 3) if c["prefill_ms"] else None,
            exact_vs_target=sum(r["exact"][arm] for r in rows), n=len(rows),
            q_calls_per_token=round(q_calls / tokens, 4), p_calls_per_token=round(c["rounds"] / tokens, 4),
            committed_per_p_call=round(tokens / rounds, 3) if c["rounds"] else None, draft_tokens_per_round=round(c["draft_tokens"] / rounds, 2)
            if c["draft_tokens"] else None, verify_ms_per_p_call=round(c["verify_ms"] / rounds, 2),
            draft_ms_per_token=round(c["draft_ms"] / tokens, 2), branch_wins=c["p_branch_wins"],
            handoff_early=c["handoff_early"])
    return table


def cost_model(rows, arms):
    """Least squares over per-prompt totals of the retrieval-tree arms."""
    qx, qy, px, py = [], [], [], []
    for r in rows:
        for arm in arms:
            c = r["runs"][arm]["counts"]
            if not c.get("rounds"):
                continue
            qx.append([c.get("draft_forwards", 0) + c.get("q_fill_calls", 0), c.get("q_candidate_nodes", c.get("tree_nodes", 0))])
            qy.append(c.get("draft_ms", 0))
            px.append([c["rounds"], c.get("draft_tokens", 0), c.get("verifier_branch_nodes", 0)])  # noqa
            py.append(c.get("verify_ms", 0))

    def fit(x, y, names):
        x, y = np.array(x, float), np.array(y, float)
        if len(y) < len(names) + 1:
            return None
        coef, *_ = np.linalg.lstsq(x, y, rcond=None)
        pred = x @ coef
        r2 = 1 - ((y - pred) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-9)
        return dict(zip(names, np.round(coef, 4).tolist()), r2=round(float(r2), 4), n=len(y))

    return dict(q_draft_ms=fit(qx, qy, ["ms_per_q_call", "ms_per_q_node"]),
                p_verify_ms=fit(px, py, ["ms_per_p_call", "ms_per_draft_token", "ms_per_branch_node"]))


def order_effect(rows, arms):
    """Slope of log(arm wall / reference-free mean) against the arm's slot in the run order."""
    out = {}
    for arm in arms:
        xs, ys = [], []
        for r in rows:
            mean = np.mean([r["runs"][a]["counts"]["wall_ms"] for a in arms])
            xs.append(r["order"].index(arm))
            ys.append(np.log(r["runs"][arm]["counts"]["wall_ms"] / mean))
        if len(set(xs)) > 1:
            out[arm] = round(float(np.polyfit(xs, ys, 1)[0]), 5)
    return out


def mismatches(rows):
    items = []
    for r in rows:
        for arm, d in r["mismatch"].items():
            items.append(dict(prompt=r["prompt"], dataset=r["dataset"], arm=arm, **d))
    return items


def verdicts(contrasts, table, n):
    def line(key, text):
        c = contrasts.get(key)
        if not c:
            return None
        lo, hi = c["ci95"]
        sign = "tốt hơn" if lo > 1 else ("kém hơn" if hi < 1 else "không khác biệt rõ")
        return f"- {text}: {c['speedup']:.3f}× [{lo:.3f}; {hi:.3f}] → {sign}"

    out = [line(f"fuse_stop_vs_fuse_only", "H-stop: dừng theo chi phí so với không dừng"),
           line("fuse_stop_vs_fuse_len8", "Dừng động so với draft cố định 8"),
           line("fuse_stop_vs_fuse_static", "Cost-aware so với ngưỡng hazard cố định (SpecDec++)"),
           line("fuse_stop_vs_fuse_qconf", "Cost-aware so với ngưỡng confidence thuần của Q"),
           line("fixed2_stop_vs_fuse_stop", "H-hedge: lane + dừng so với chỉ dừng"),
           line("fixed2_stop_vs_roots_stop", "Lane so với chỉ runner-up (cùng có dừng)"),
           line("fixed2_stop_vs_fixed2", "Thêm dừng vào lane"),
           line("top4_budgeted_stop_vs_fixed2_stop", "top-4 + budgeted so với bản sạch"),
           line("fixed2_stop_vs_ouro4_hist", "Method so với Ouroboros history reuse"),
           line("fixed2_stop_vs_vanilla_sd", "Method so với vanilla SD"),
           line(f"{METHOD}_vs_{REFERENCE}", "Method so với target-only P"),
           line("fuse_stop_vs_fuse_adaedl", "Cost-aware so với AdaEDL"),
           line("fixed2_stop_vs_hf_assisted", "Method so với HF assisted generation"),
           line("fixed2_stop_vs_hf_pld", "Method so với prompt lookup decoding"),
           line("fixed2_stop_vs_suffix_decoding", "Method so với SuffixDecoding"),
           line("fixed2_stop_vs_token_recycling", "Method so với Token Recycling"),
           line("fixed2_stop_vs_rest", "Method so với REST")]
    out = [x for x in out if x]
    lossless = ", ".join(f"{a} {t['exact_vs_target']}/{n}" for a, t in table.items() if a != REFERENCE)
    out.append(f"- Khớp token với target-only P: {lossless}")
    return out


def fmt_ci(c):
    return f"{c['speedup']:.3f}× [{c['ci95'][0]:.3f}; {c['ci95'][1]:.3f}]" if c else "—"


# Pre-registered in docs/DRAFTER_PREDICTIONS.vi.md before the drafter run (commit on claude/drafter-swap).
FIT_BASES = ("fuse_only", "fixed2")
HELD_BASES = ("fuse_static", "fuse_qconf", "fuse_stop", "fixed2_stop")  # those a drafter has
PREDICTIONS = (
    ("P0", "Tái lập trên câu mới: với drafter 1.5B, fixed2_stop so với W32 có CI 95% nằm trên 1,15 "
           "(run 200 câu: 1,265 [1,243; 1,286])"),
    ("P1", "Mô hình chi phí fit trên fuse_only + fixed2 dự đoán tổng wall của các cấu hình có dừng trong ±3%, "
           "với cả ba drafter"),
    ("P2", "Lợi ích của dừng (fuse_stop / fuse_only) tăng theo chi phí Q: 0.5B ≤ 1.5B ≤ 3B, và tỉ số 3B / 0.5B "
           "có CI không chứa 1"),
    ("P3", "Cost-aware so với ngưỡng cố định τ=0,55 (chỉnh cho 1.5B): chênh lệch trong ±3% với cả ba drafter, "
           "và tỉ số cost-aware/static của 3B ≥ của 0.5B"),
    ("P4", "Lợi ích hedge (fixed2_stop / fuse_stop) nằm trong [1,03; 1,09] với cả ba drafter, 3B và 0.5B khác nhau "
           "không quá 3%"),
)


def ratio_of_ratios_ci(rows, num, den, draws=2000, seed=925):
    """(den_a / num_a) / (den_b / num_b) for two (base, arm) pairs on the same prompts: e.g. the stop gain of
    one drafter over another's. Paired bootstrap over prompts, stratified by domain."""
    (ba, aa), (bb, ab) = num, den
    def value(idx):
        return (walls(rows, ba)[idx].sum() / walls(rows, aa)[idx].sum()) / (walls(rows, bb)[idx].sum() / walls(rows, ab)[idx].sum())
    all_idx = np.arange(len(rows))
    rng = np.random.default_rng(seed)
    strata = [np.array([i for i, r in enumerate(rows) if r["dataset"] == d]) for d in DOMAINS]
    strata = [s for s in strata if len(s)]
    boots = [value(np.concatenate([rng.choice(s, len(s)) for s in strata])) for _ in range(draws)]
    return dict(n=len(rows), value=round(float(value(all_idx)), 4),
                ci95=[round(float(x), 4) for x in np.percentile(boots, [2.5, 97.5])])


def cost_validation(rows, drafter):
    """Fit per-call costs on the drafter's non-stop arms, predict the total wall of its stop arms (out of sample)."""
    def feats(c):
        return ([c.get("draft_forwards", 0) + c.get("q_fill_calls", 0), c.get("q_candidate_nodes", c.get("tree_nodes", 0))],
                [c["rounds"], c.get("draft_tokens", 0), c.get("verifier_branch_nodes", 0)], [1.0, c["rounds"]])
    fit = [r["runs"][f"{drafter}:{b}"]["counts"] for r in rows for b in FIT_BASES]
    fit = [c for c in fit if c.get("rounds")]
    if len(fit) < 6:
        return None
    coefs = []
    for k, target in enumerate(("draft_ms", "verify_ms", None)):
        x = np.array([feats(c)[k] for c in fit], float)
        y = np.array([c["wall_ms"] - c.get("draft_ms", 0) - c.get("verify_ms", 0) if target is None else c.get(target, 0)
                      for c in fit], float)
        coefs.append(np.linalg.lstsq(x, y, rcond=None)[0])
    names = (["ms_per_q_call", "ms_per_q_node"], ["ms_per_p_call", "ms_per_draft_token", "ms_per_branch_node"],
             ["ms_per_prompt", "ms_per_round"])
    out = dict(coefficients={n: round(float(v), 4) for ns, cf in zip(names, coefs) for n, v in zip(ns, cf)}, held_out={})
    for b in (b for b in HELD_BASES if f"{drafter}:{b}" in rows[0]["runs"]):
        arm = f"{drafter}:{b}"
        counts = [r["runs"][arm]["counts"] for r in rows]
        pred = sum(sum(float(np.dot(f, cf)) for f, cf in zip(feats(c), coefs)) for c in counts if c.get("rounds"))
        real = sum(c["wall_ms"] for c in counts if c.get("rounds"))
        out["held_out"][b] = dict(predicted_ms=round(pred), measured_ms=round(real), error=round(pred / real - 1, 4))
    out["max_abs_error"] = max(abs(v["error"]) for v in out["held_out"].values())
    return out


def build_drafter(manifest, rows):
    """Report for the drafter-swap suite: per-drafter tables, out-of-sample cost check, pre-registered predictions."""
    arms = manifest["arms"]
    suite = manifest["suite"]
    planned = len(manifest["prompts"])
    complete = bool(rows) and len(rows) == planned
    predictions = PREDICTIONS if suite == "drafter" else PREDICTIONS[1:]
    verdict = {key: "chưa đủ dữ liệu" for key, _ in predictions}
    result = dict(suite=suite, completed=len(rows), planned=planned, complete=complete, groups={},
                  drafters={}, cross={}, predictions=verdict, order_effect={}, mismatches=[])
    md = [f"# Đổi drafter: {len(rows)}/{planned} câu (revision {manifest['revision'][:10]})", ""]
    if suite == "drafter":
        md += ["Tập test gồm 100 câu mới. Drafter 1.5B chạy lại trên cùng các câu để làm mốc."]
    else:
        md += ["Tập test gồm đúng 200 câu của Main theo cùng thứ tự. P0 áp dụng cho bộ 100 câu mới."]
    md += ["Ngưỡng và prior hazard giữ nguyên như khi chỉnh cho 1.5B. "
           "Speedup = tổng wall baseline / tổng wall cấu hình.", ""]
    if not complete:
        md += [f"Báo cáo checkpoint. Các dự đoán được chấm sau khi hoàn thành đủ {planned} câu.", ""]
    if not rows:
        md += ["Chưa có câu nào hoàn thành.", ""]
        return manifest, rows, result, "\n".join(md)

    groups = {"all": rows, **{d: [r for r in rows if r["dataset"] == d] for d in DOMAINS}}
    for name, group in groups.items():
        if not group:
            continue
        keys = [(REFERENCE, a) for a in arms if a != REFERENCE] + list(SUITES["drafter"][1])
        result["groups"][name] = dict(arms=arm_table(group, arms), contrasts={f"{a}_vs_{b}": ratio_ci(group, b, a) for b, a in keys})
    c = result["groups"]["all"]["contrasts"]
    for d in DRAFTERS:
        info = dict(cost=cost_validation(rows, d))
        info["stop_gain"] = c[f"{d}:fuse_stop_vs_{d}:fuse_only"]
        info["cost_vs_static"] = c[f"{d}:fuse_stop_vs_{d}:fuse_static"]
        info["cost_vs_qconf"] = c.get(f"{d}:fuse_stop_vs_{d}:fuse_qconf")
        info["hedge_gain"] = c[f"{d}:fixed2_stop_vs_{d}:fuse_stop"]
        info["method_vs_w32"] = c[f"{d}:fixed2_stop_vs_{d}:{BASE}"]
        result["drafters"][d] = info
    q05, q3 = "q05", "q3"
    cross = dict(
        stop_gain_q3_over_q05=ratio_of_ratios_ci(rows, (f"{q3}:fuse_only", f"{q3}:fuse_stop"), (f"{q05}:fuse_only", f"{q05}:fuse_stop")),
        static_ratio_q3_over_q05=ratio_of_ratios_ci(rows, (f"{q3}:fuse_static", f"{q3}:fuse_stop"), (f"{q05}:fuse_static", f"{q05}:fuse_stop")),
        hedge_gain_q3_over_q05=ratio_of_ratios_ci(rows, (f"{q3}:fuse_stop", f"{q3}:fixed2_stop"), (f"{q05}:fuse_stop", f"{q05}:fixed2_stop")))
    result["cross"] = cross
    D = result["drafters"]

    def ok(flag):
        return "đạt" if flag else "không đạt"
    if complete:
        gains = [D[d]["stop_gain"]["speedup"] for d in ("q05", "q15", "q3")]
        if suite == "drafter":
            verdict["P0"] = ok(D["q15"]["method_vs_w32"]["ci95"][0] > 1.15)
        verdict.update({
            "P1": ok(all(D[d]["cost"] and D[d]["cost"]["max_abs_error"] <= 0.03 for d in DRAFTERS)),
            "P2": ok(gains[0] <= gains[1] <= gains[2] and cross["stop_gain_q3_over_q05"]["ci95"][0] > 1),
            "P3": ok(all(abs(D[d]["cost_vs_static"]["speedup"] - 1) <= 0.03 for d in DRAFTERS)
                     and cross["static_ratio_q3_over_q05"]["value"] >= 1),
            "P4": ok(all(1.03 <= D[d]["hedge_gain"]["speedup"] <= 1.09 for d in DRAFTERS)
                     and abs(cross["hedge_gain_q3_over_q05"]["value"] - 1) <= 0.03),
        })
    md += ["## Dự đoán đăng ký trước", "", "| | Dự đoán | Kết quả |", "|---|---|---|"]
    md += [f"| {k} | {text} | {verdict[k]} |" for k, text in predictions]
    md += ["", "| Đại lượng | 0.5B | 1.5B | 3B | 3B / 0.5B |", "|---|---|---|---|---|"]
    for label, key, ck in (("fixed2_stop / W32", "method_vs_w32", None),
                           ("Dừng / không dừng", "stop_gain", "stop_gain_q3_over_q05"),
                           ("Cost-aware / static τ=0,55", "cost_vs_static", "static_ratio_q3_over_q05"),
                           ("Cost-aware / confidence Q", "cost_vs_qconf", None),
                           ("Hedge (fixed2_stop / fuse_stop)", "hedge_gain", "hedge_gain_q3_over_q05")):
        x = cross.get(ck) if ck else None
        cell = f"{x['value']:.3f} [{x['ci95'][0]:.3f}; {x['ci95'][1]:.3f}]" if x else "—"
        md.append(f"| {label} | " + " | ".join(fmt_ci(D[d][key]) for d in ("q05", "q15", "q3")) + f" | {cell} |")
    for d in DRAFTERS:
        name = manifest.get("baselines", {}).get("drafters", {}).get(d, {}).get("model", DRAFTERS[d][0])
        md += ["", f"## {name}", "",
               f"| Cấu hình | tok/s | × target-only P | × {d}:W32 | Khớp P | Lượt Q/token | Lượt P/token | Token/lượt P |",
               "|---|---|---|---|---|---|---|---|"]
        for b in DRAFTER_BASES[d]:
            arm = f"{d}:{b}"
            t = result["groups"]["all"]["arms"][arm]
            vs_base = ratio_ci(rows, f"{d}:{BASE}", arm) if b != BASE else None
            md.append(f"| {LABELS.get(b, b)} | {t['tok_per_s']} | {fmt_ci(c.get(f'{arm}_vs_{REFERENCE}'))} | "
                      f"{fmt_ci(vs_base) if vs_base else '1'} | {t['exact_vs_target']}/{t['n']} | {t['q_calls_per_token']} | "
                      f"{t['p_calls_per_token']} | {t['committed_per_p_call']} |")
        cv = D[d]["cost"]
        if cv:
            md += ["", "Mô hình chi phí (fit trên fuse_only + fixed2): " +
                   ", ".join(f"{k} {v}" for k, v in cv["coefficients"].items()), "",
                   "| Cấu hình giữ lại | Dự đoán (s) | Đo (s) | Sai số |", "|---|---|---|---|"]
            md += [f"| {b} | {v['predicted_ms']/1000:.1f} | {v['measured_ms']/1000:.1f} | {v['error']:+.1%} |"
                   for b, v in cv["held_out"].items()]
    md += ["", "## Các cặp đối chứng", "", "| Cặp | Tất cả | MATH-500 | GSM8K |", "|---|---|---|---|"]
    for b, a in SUITES["drafter"][1]:
        cells = [fmt_ci(result["groups"][g]["contrasts"].get(f"{a}_vs_{b}")) if g in result["groups"] else "—"
                 for g in ("all",) + DOMAINS]
        md.append(f"| {a} vs {b} | " + " | ".join(cells) + " |")
    result["order_effect"] = order_effect(rows, arms)
    result["mismatches"] = mismatches(rows)
    md += ["", f"Lệch token so với target-only P: {len(result['mismatches'])} cặp (cấu hình, câu).", "",
           "## Ảnh hưởng thứ tự chạy", "", "```", json.dumps(result["order_effect"], indent=1), "```"]
    return manifest, rows, result, "\n".join(md) + "\n"


# P's cost per extra branch node from the 200-prompt cost fit (static arms carry no branch nodes to refit it).
BRANCH_NODE_MS = .35
# Pre-registered in docs/DRAFTER_TAU_PREDICTIONS.vi.md before the drafter-tau run.
TAU_PREDICTIONS = (
    ("T1", "Quy tắc cost_full (tính cả chi phí P theo token) nhanh hơn cost hiện tại: gộp ba drafter, CI 95% nằm trên 1"),
    ("T2", "Ngưỡng cố định tốt nhất trong {0,40; 0,55; 0,70; 0,85} dịch sang phải theo chi phí drafter "
           "(0.5B ≤ 1.5B ≤ 3B), và với 3B là 0,70 trở lên"),
    ("T3", "τ* tính từ λ, C_Q, ȳ và chi phí P theo token chỉ đúng đỉnh: ngưỡng lưới gần τ* nhất chậm hơn "
           "ngưỡng tốt nhất không quá 1%, cả ba drafter"),
    ("T4", "cost_full tự thích nghi đạt ít nhất 99% tốc độ của ngưỡng cố định tốt nhất (chọn sau khi biết kết quả), cả ba drafter"),
    ("T5", "Hedge vẫn cộng thêm trên cost_full: fixed2_full / fuse_full trong [1,03; 1,10] và fixed2_full ≥ 0,995 × "
           "fixed2_stop, cả ba drafter"),
)


def tau_quantities(rows, d):
    """Per-drafter call-cost fit on the static-threshold arms and the predicted threshold tau* (Theorem 1)."""
    qx, qy, px, py = [], [], [], []
    for r in rows:
        for b in TAU_STATIC:
            c = r["runs"][f"{d}:{b}"]["counts"]
            if not c.get("rounds"):
                continue
            qx.append([c.get("draft_forwards", 0) + c.get("q_fill_calls", 0), c.get("q_candidate_nodes", 0)])
            qy.append(c.get("draft_ms", 0))
            px.append([c["rounds"], c.get("draft_tokens", 0), c.get("verifier_branch_nodes", 0)])
            py.append(c.get("verify_ms", 0))
    if len(qy) < 8:
        return None
    a_q, b_n = np.linalg.lstsq(np.array(qx, float), np.array(qy, float), rcond=None)[0]
    a_p, b_p, _ = np.linalg.lstsq(np.array(px, float), np.array(py, float), rcond=None)[0]

    def tot(arm, k):
        return sum(r["runs"][arm]["counts"].get(k, 0) or 0 for r in rows)
    arm = f"{d}:fuse_full"
    calls = tot(arm, "draft_forwards") + tot(arm, "q_fill_calls")
    lam = sum(len(r["runs"][arm]["tokens"]) for r in rows) / tot(arm, "wall_ms")
    ybar = tot(arm, "draft_tokens") / max(tot(arm, "draft_forwards"), 1)
    c_q = a_q + max(b_n, 0.) * tot(arm, "q_candidate_nodes") / max(calls, 1)
    return dict(ms_per_q_call=round(float(a_q), 2), ms_per_q_node=round(float(b_n), 4), ms_per_p_call=round(float(a_p), 2),
                ms_per_draft_token=round(float(b_p), 3), lam_tok_per_ms=round(lam, 5), ybar=round(ybar, 3),
                c_q=round(float(c_q), 2), tau_q_only=round(float(lam * c_q / ybar), 3),
                tau_full=round(float(lam * (c_q + max(b_p, 0.) * ybar) / ybar), 3))


def hedge_accounting(rows, d, a="fuse_full", b="fixed2_full", node_ms=None):
    """Proposition 2: predicted hedge gain from per-round extra tokens and extra verify nodes."""
    def tot(arm, k):
        return sum(r["runs"][arm]["counts"].get(k, 0) or 0 for r in rows)
    A, B = f"{d}:{a}", f"{d}:{b}"
    ra, rb = tot(A, "rounds"), tot(B, "rounds")
    y = sum(len(r["runs"][A]["tokens"]) for r in rows) / ra
    t = tot(A, "wall_ms") / ra
    dy = tot(B, "p_branch_extra_committed") / rb
    dt = (node_ms or 0.) * tot(B, "verifier_branch_nodes") / rb
    meas = (tot(A, "wall_ms") / sum(len(r["runs"][A]["tokens"]) for r in rows)) / (
        tot(B, "wall_ms") / sum(len(r["runs"][B]["tokens"]) for r in rows))
    return dict(win_rate=round(tot(B, "p_branch_wins") / rb, 3), extra_tokens_per_round=round(dy, 3),
                predicted=round(((y + dy) / y) / ((t + dt) / t), 4), measured=round(meas, 4))


def build_tau(manifest, rows):
    """Report for the threshold study: sweep curves, tau*, cost_full and the pre-registered T1-T5."""
    arms = manifest["arms"]
    planned = len(manifest["prompts"])
    complete = bool(rows) and len(rows) == planned
    verdict = {k: "chưa đủ dữ liệu" for k, _ in TAU_PREDICTIONS}
    result = dict(suite=TAU_SUITE, completed=len(rows), planned=planned, complete=complete, groups={}, drafters={},
                  predictions=verdict, order_effect={}, mismatches=[])
    md = [f"# Ngưỡng dừng tối ưu: {len(rows)}/{planned} câu (revision {manifest['revision'][:10]})", "",
          "Kiểm định Định lý 1: quét ngưỡng cố định 0,40 / 0,55 / 0,70 / 0,85, quy tắc cost hiện tại và cost_full "
          "(tính cả chi phí P theo token) cho ba drafter, trên 100 câu của bộ đổi drafter. "
          "Speedup = tổng wall baseline / tổng wall cấu hình.", ""]
    if not complete:
        md += [f"Báo cáo checkpoint. Các dự đoán được chấm sau khi hoàn thành đủ {planned} câu.", ""]
    if not rows:
        return manifest, rows, result, "\n".join(md + ["Chưa có câu nào hoàn thành.", ""])
    groups = {"all": rows, **{g: [r for r in rows if r["dataset"] == g] for g in DOMAINS}}
    for name, group in groups.items():
        if group:
            keys = [(REFERENCE, a) for a in arms if a != REFERENCE] + list(SUITES[TAU_SUITE][1])
            result["groups"][name] = dict(arms=arm_table(group, arms),
                                          contrasts={f"{a}_vs_{b}": ratio_ci(group, b, a) for b, a in keys})
    c = result["groups"]["all"]["contrasts"]
    for d in DRAFTERS:
        speed = {b: ratio_ci(rows, f"{d}:fuse_static", f"{d}:{b}") for b in (*TAU_STATIC, "fuse_stop", "fuse_full")}
        best = max(TAU_STATIC, key=lambda b: speed[b]["speedup"])
        tq = tau_quantities(rows, d)
        near = min(TAU_STATIC, key=lambda b: abs(TAU_STATIC[b] - tq["tau_full"])) if tq else None
        result["drafters"][d] = dict(
            vs_static=speed, best_static=best, best_tau=TAU_STATIC[best], tau=tq, nearest_static=near,
            full_vs_stop=c[f"{d}:fuse_full_vs_{d}:fuse_stop"], hedge_full=c[f"{d}:fixed2_full_vs_{d}:fuse_full"],
            full_hedge_vs_stop_hedge=c[f"{d}:fixed2_full_vs_{d}:fixed2_stop"],
            hedge_accounting=hedge_accounting(rows, d, node_ms=BRANCH_NODE_MS))
    D = result["drafters"]
    pooled_stop = [f"{d}:fuse_stop" for d in DRAFTERS]
    pooled_full = [f"{d}:fuse_full" for d in DRAFTERS]

    def pooled(idx):
        return sum(walls(rows, a)[idx].sum() for a in pooled_stop) / sum(walls(rows, a)[idx].sum() for a in pooled_full)
    rng = np.random.default_rng(925)
    strata = [np.array([i for i, r in enumerate(rows) if r["dataset"] == g]) for g in DOMAINS]
    strata = [x for x in strata if len(x)]
    boots = [pooled(np.concatenate([rng.choice(x, len(x)) for x in strata])) for _ in range(2000)]
    result["pooled_full_vs_stop"] = dict(value=round(float(pooled(np.arange(len(rows)))), 4),
                                         ci95=[round(float(v), 4) for v in np.percentile(boots, [2.5, 97.5])])
    if complete:
        def ok(flag):
            return "đạt" if flag else "không đạt"
        bt = [D[d]["best_tau"] for d in ("q05", "q15", "q3")]
        sp = lambda d, b: D[d]["vs_static"][b]["speedup"]
        verdict.update(
            T1=ok(result["pooled_full_vs_stop"]["ci95"][0] > 1),
            T2=ok(bt[0] <= bt[1] <= bt[2] and bt[2] >= .70),
            T3=ok(all(D[d]["nearest_static"] and sp(d, D[d]["nearest_static"]) >= .99 * sp(d, D[d]["best_static"])
                      for d in DRAFTERS)),
            T4=ok(all(sp(d, "fuse_full") >= .99 * sp(d, D[d]["best_static"]) for d in DRAFTERS)),
            T5=ok(all(1.03 <= D[d]["hedge_full"]["speedup"] <= 1.10 and D[d]["full_hedge_vs_stop_hedge"]["speedup"] >= .995
                      for d in DRAFTERS)))
    md += ["## Dự đoán đăng ký trước", "", "| | Dự đoán | Kết quả |", "|---|---|---|"]
    md += [f"| {k} | {text} | {verdict[k]} |" for k, text in TAU_PREDICTIONS]
    pf = result["pooled_full_vs_stop"]
    md += ["", f"cost_full so với cost, gộp ba drafter: {pf['value']:.3f}× [{pf['ci95'][0]:.3f}; {pf['ci95'][1]:.3f}]", "",
           "## Quét ngưỡng (× ngưỡng cố định 0,55 của cùng drafter)", "",
           "| Drafter | τ 0,40 | τ 0,55 | τ 0,70 | τ 0,85 | cost | cost_full | Ngưỡng tốt nhất | τ* (chỉ Q) | τ* (đủ) |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for d in DRAFTERS:
        x, tq = D[d], D[d]["tau"] or {}
        cells = [fmt_ci(x["vs_static"][b]) if b != "fuse_static" else "1" for b in (*TAU_STATIC, "fuse_stop", "fuse_full")]
        md.append(f"| {d} | " + " | ".join(cells) + f" | {x['best_tau']:.2f} | {tq.get('tau_q_only', '—')} | {tq.get('tau_full', '—')} |")
    md += ["", "## Chi phí đo được và hedge", "",
           "| Drafter | ms/lượt Q | ms/lượt P | ms/token nháp P | λ (token/ms) | ȳ | cost_full / cost | "
           "Hedge trên cost_full | Hedge dự đoán (Mệnh đề 2) | Tỉ lệ thắng |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for d in DRAFTERS:
        x, tq, h = D[d], D[d]["tau"] or {}, D[d]["hedge_accounting"]
        md.append(f"| {d} | {tq.get('c_q', '—')} | {tq.get('ms_per_p_call', '—')} | {tq.get('ms_per_draft_token', '—')} | "
                  f"{tq.get('lam_tok_per_ms', '—')} | {tq.get('ybar', '—')} | {fmt_ci(x['full_vs_stop'])} | "
                  f"{fmt_ci(x['hedge_full'])} | {h['predicted']:.3f}× | {h['win_rate']:.1%} |")
    md += ["", "## Bảng cấu hình", "", "| Cấu hình | tok/s | × target-only P | Khớp P | Lượt Q/token | Token/lượt P |",
           "|---|---|---|---|---|---|"]
    for arm in arms:
        t = result["groups"]["all"]["arms"][arm]
        md.append(f"| {arm} | {t['tok_per_s']} | {fmt_ci(c.get(f'{arm}_vs_{REFERENCE}')) if arm != REFERENCE else '1'} | "
                  f"{t['exact_vs_target']}/{t['n']} | {t['q_calls_per_token']} | {t['committed_per_p_call']} |")
    result["order_effect"] = order_effect(rows, arms)
    result["mismatches"] = mismatches(rows)
    gaps = [m["top1_minus_top2"] for m in result["mismatches"]]
    md += ["", f"Lệch token so với target-only P: {len(gaps)} cặp; khoảng cách logit top-1/top-2 lớn nhất "
           f"{max(gaps) if gaps else 0:.4f}.", "", "## Ảnh hưởng thứ tự chạy", "", "```",
           json.dumps(result["order_effect"], indent=1), "```"]
    return manifest, rows, result, "\n".join(md) + "\n"


def build(path):
    manifest, rows = load(path)
    if manifest.get("suite") == TAU_SUITE:
        return build_tau(manifest, rows)
    if manifest.get("suite") in DRAFTER_SUITES:
        return build_drafter(manifest, rows)
    arms = manifest["arms"]
    pairs = SUITES[manifest.get("suite", "main")][1]
    from frontier_e2e_core import ARMS as FRONTIER_ARMS
    frontier = [a for a in arms if a in FRONTIER_ARMS]
    groups = {"all": rows, **{d: [r for r in rows if r["dataset"] == d] for d in DOMAINS}}
    result = dict(completed=len(rows), planned=len(manifest["prompts"]), groups={})
    for name, group in groups.items():
        if not group:
            continue
        keys = ([(REFERENCE, a) for a in arms if a != REFERENCE] + [(BASE, a) for a in arms if a not in (BASE, REFERENCE)]
                + list(pairs) + [(a, METHOD) for a in arms if a not in (METHOD, REFERENCE)]
                + ([("fuse_adaedl", "fuse_stop")] if "fuse_adaedl" in arms else []))
        contrasts = {f"{a}_vs_{b}": ratio_ci(group, b, a) for b, a in keys}
        result["groups"][name] = dict(arms=arm_table(group, arms), contrasts=contrasts)
    result["cost_model"] = cost_model(rows, frontier)
    result["order_effect"] = order_effect(rows, arms)
    result["mismatches"] = mismatches(rows)
    all_ = result["groups"]["all"]
    md = [f"# Full evaluation: {len(rows)}/{len(manifest['prompts'])} câu (revision {manifest['revision'][:10]})", "",
          "Speedup = tổng wall time của baseline / tổng wall time của cấu hình, trên cùng các câu. "
          "Khoảng tin cậy 95%: bootstrap theo câu phân tầng theo domain; cột block là block bootstrap 10 câu liên tiếp.", "",
          "## Kết luận tự động", "", *verdicts(all_["contrasts"], all_["arms"], len(rows)), "",
          "## Bảng chính", "",
          "| Cấu hình | tok/s | × target-only P | × W32 | Khớp P | Lượt Q/token | Lượt P/token | Token/lượt P | ms verify/lượt P |",
          "|---|---|---|---|---|---|---|---|---|"]
    for arm in arms:
        t = all_["arms"][arm]
        vs_ref = all_["contrasts"].get(f"{arm}_vs_{REFERENCE}")
        vs_base = all_["contrasts"].get(f"{arm}_vs_{BASE}")
        md.append(f"| {LABELS.get(arm, arm)} | {t['tok_per_s']} | {fmt_ci(vs_ref) if arm != REFERENCE else '1'} | "
                  f"{fmt_ci(vs_base) if arm != BASE else '1'} | {t['exact_vs_target']}/{t['n']} | {t['q_calls_per_token']} | "
                  f"{t['p_calls_per_token']} | {t['committed_per_p_call']} | {t['verify_ms_per_p_call']} |")
    for title, arms_ in (("Quy tắc dừng (so với fuse_only)", STOP_RULES), ("Hedging (so với fuse_stop)", HEDGING)):
        if not all(a in arms for a in arms_):
            continue
        ref = arms_[0]
        md += ["", f"## {title}", "", "| Cấu hình | × tham chiếu | CI block | Token draft/round | Dừng sớm | Thắng/câu |",
               "|---|---|---|---|---|---|"]
        for arm in arms_[1:]:
            c = ratio_ci(rows, ref, arm)
            t = all_["arms"][arm]
            md.append(f"| {LABELS.get(arm, arm)} | {fmt_ci(c)} | [{c['ci95_block'][0]:.3f}; {c['ci95_block'][1]:.3f}] | "
                      f"{t['draft_tokens_per_round']} | {t['handoff_early']} | {c['prompt_wins']}/{c['n']} |")
    if all(a in arms for a in RELATED_TABLE):
        md += ["", "## Các bài liên quan (cùng cặp model, cùng câu, cùng phiên)", "",
               "| Cấu hình | × target-only P | × W32 | Method nhanh hơn | Khớp P | Lượt P/token | Token/lượt P |",
               "|---|---|---|---|---|---|---|"]
        for arm in RELATED_TABLE:
            t = all_["arms"][arm]
            vs_m = all_["contrasts"].get(f"{METHOD}_vs_{arm}")
            md.append(f"| {LABELS.get(arm, arm)} | {fmt_ci(all_['contrasts'].get(f'{arm}_vs_{REFERENCE}'))} | "
                      f"{fmt_ci(all_['contrasts'].get(f'{arm}_vs_{BASE}')) if arm != BASE else '1'} | "
                      f"{fmt_ci(vs_m) if arm != METHOD else '—'} | {t['exact_vs_target']}/{t['n']} | "
                      f"{t['p_calls_per_token'] if t['p_calls_per_token'] else '—'} | {t['committed_per_p_call'] if t['p_calls_per_token'] else '—'} |")
        md.append("")
        md.append("HF generate không trả về số lượt gọi model, nên các cột lượt P để trống cho hai cấu hình HF.")
    md += ["", "## Theo domain (× W32)", "", "| Cấu hình | MATH-500 | GSM8K |", "|---|---|---|"]
    for arm in arms:
        if arm == BASE:
            continue
        cells = [fmt_ci(result["groups"][d]["contrasts"].get(f"{arm}_vs_{BASE}")) if d in result["groups"] else "—"
                 for d in DOMAINS]
        md.append(f"| {LABELS.get(arm, arm)} | {cells[0]} | {cells[1]} |")
    md += ["", "## Các cặp đối chứng", "", "| Cặp | Tất cả câu | CI block | Chỉ câu cùng output |", "|---|---|---|---|"]
    for b, a in pairs:
        c = all_["contrasts"][f"{a}_vs_{b}"]
        same = [r for r in rows if r["runs"][a]["tokens"] == r["runs"][b]["tokens"]]
        cs = ratio_ci(same, b, a)
        md.append(f"| {a} vs {b} | {fmt_ci(c)} | [{c['ci95_block'][0]:.3f}; {c['ci95_block'][1]:.3f}] | "
                  f"{fmt_ci(cs)} (n={len(same)}) |")
    mm = result["mismatches"]
    near = sum(1 for m in mm if m["top1_minus_top2"] < 0.5)
    md += ["", "## Khớp output với target-only P", "",
           f"{len(mm)} cặp (cấu hình, câu) lệch. {near} cặp có khoảng cách logit top-1/top-2 của P tại vị trí lệch "
           "< 0,5, tức near-tie fp16. Cặp có khoảng cách lớn cần kiểm tra như lỗi logic.", "",
           "| Cấu hình | Câu | Vị trí | top1−top2 | logit(P) − logit(cấu hình) |", "|---|---|---|---|---|"]
    for m in sorted(mm, key=lambda m: -m["top1_minus_top2"])[:40]:
        md.append(f"| {m['arm']} | {m['prompt']} | {m['position']} | {m['top1_minus_top2']:.3f} | {m['reference_minus_other']:.3f} |")
    cm = result["cost_model"]
    md += ["", "## Mô hình chi phí (hồi quy trên các cấu hình cây)", "", "```", json.dumps(cm, indent=1), "```",
           "", "## Ảnh hưởng thứ tự chạy", "",
           "Hệ số dốc của log(wall / trung bình các cấu hình) theo vị trí trong thứ tự; gần 0 là không thiên lệch.", "",
           "```", json.dumps(result["order_effect"], indent=1), "```"]
    return manifest, rows, result, "\n".join(md) + "\n"


def tables(result):
    files = {}
    for name, group in result["groups"].items():
        buf = io.StringIO(newline="")
        rows = [dict(arm=a, **t) for a, t in group["arms"].items()]
        w = csv.DictWriter(buf, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
        files[f"arms_{name}.csv"] = buf.getvalue()
        buf = io.StringIO(newline="")
        w = csv.writer(buf)
        w.writerow(["contrast", "n", "speedup", "ci_low", "ci_high", "block_low", "block_high", "prompt_wins"])
        for key, c in group["contrasts"].items():
            if c:
                w.writerow([key, c["n"], c["speedup"], *c["ci95"], *c["ci95_block"], c["prompt_wins"]])
        files[f"contrasts_{name}.csv"] = buf.getvalue()
    buf = io.StringIO(newline="")
    mm = result["mismatches"]
    if mm:
        w = csv.DictWriter(buf, fieldnames=list(mm[0]))
        w.writeheader()
        w.writerows(mm)
    files["mismatches.csv"] = buf.getvalue()
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    manifest, rows, result, md = build(args.results)
    out = args.output or args.results.parent
    out.mkdir(parents=True, exist_ok=True)
    with ZipFile(out/"full_eval_analysis.zip", "w", ZIP_DEFLATED) as archive:
        archive.writestr("full_eval_report.md", md)
        archive.writestr("analysis.json", json.dumps(result, indent=1))
        for name, text in tables(result).items():
            archive.writestr(name, text)
    (out/"full_eval_report.md").write_text(md, encoding="utf-8")
    print(md)
    print(out/"full_eval_analysis.zip")


if __name__ == "__main__":
    main()
