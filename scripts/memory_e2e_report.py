"""Report for the E2E memory suite (benchmark_full_eval.py --suite memory) with the pre-registered checks of
docs/MEMORY_E2E_PREDICTIONS.vi.md. Speedup = total base wall time / total arm wall time on the same prompts,
95% CI by prompt bootstrap stratified by domain (and a 10-prompt block bootstrap)."""

import argparse
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from benchmark_full_eval import SUITES
from full_eval_report import fmt_ci, load, ratio_ci
from suffix_lab.evaluation.predictions import PREDICTIONS, limit

DOMAINS = ("math500", "gsm8k")
LABELS = {"math500": "MATH-500", "gsm8k": "GSM8K", "humaneval": "HumanEval", "mbpp": "MBPP"}


def arm_stats(rows, arm):
    tokens = sum(len(r["runs"][arm]["tokens"]) for r in rows)
    c = lambda k: sum(r["runs"][arm]["counts"].get(k, 0) for r in rows)  # noqa: E731
    return dict(tok_per_s=round(1000 * tokens / c("wall_ms"), 2), tokens=tokens, wall_s=round(c("wall_ms") / 1000, 1),
                q_calls=c("draft_forwards"), p_calls=c("rounds"),
                q_calls_per_token=round(c("draft_forwards") / tokens, 4), p_calls_per_token=round(c("rounds") / tokens, 4),
                select_ms_per_prompt=round(c("memory_select_ms") / len(rows), 1),
                index_update_ms_per_prompt=round(c("index_update_ms") / len(rows), 1),
                exact_vs_target=sum(bool(r["exact"][arm]) for r in rows), n=len(rows))


def check(name, ok, value):
    return dict(id=name, prediction=PREDICTIONS[name]['prediction'], held=bool(ok), observed=value)


def predictions(rows, stats):
    s = lambda b, a: ratio_ci(rows, b, a)  # noqa: E731
    q_cut = lambda b, a: 1 - stats[a]["q_calls"] / stats[b]["q_calls"]  # noqa: E731
    m1 = s("fixed2_stop", "fixed2_stop+mem_all")
    m2 = q_cut("fuse_stop", "fuse_stop+mem_all")
    m3 = s("fixed2_stop", "fixed2_stop+mem_sim128")
    gain_all, gain_sim = m1["speedup"] - 1, m3["speedup"] - 1
    exact = {a: stats[a]["exact_vs_target"] for a in stats}
    return [
        check("P1", m1["ci95"][0] > limit("P1", "ci_min") and limit("P1", "speedup_min") <= m1["speedup"] <= limit("P1", "speedup_max"), fmt_ci(m1)),
        check("P2", limit("P2", "q_cut_min") <= m2 <= limit("P2", "q_cut_max"), f"{100 * m2:.1f}%"),
        check("P3", m3["speedup"] >= limit("P3", "speedup_min") and gain_all > 0 and gain_sim >= limit("P3", "gain_share_min") * gain_all,
              f"{fmt_ci(m3)}; tỉ lệ lợi {gain_sim / gain_all:.0%}" if gain_all > 0 else fmt_ci(m3)),
        check("P4", all(abs(exact[a] - exact[a.split("+")[0]]) <= limit("P4", "match_delta_max") for a in exact if "+" in a),
              {a: exact[a] for a in exact}),
    ]


def predictions_sel(rows, stats):
    s = lambda b, a: ratio_ci(rows, b, a)  # noqa: E731
    all_, s128, s64 = (s("fixed2_stop", f"fixed2_stop+{m}") for m in ("mem_all", "mem_sim128", "mem_sim64"))
    gain_all = all_["speedup"] - 1
    select = {a: stats[a]["select_ms_per_prompt"] for a in stats if "mem_sim" in a}
    return [
        check("P5", s128["ci95"][0] > limit("P5", "ci_min") and s128["speedup"] >= limit("P5", "speedup_min") and gain_all > 0
              and s128["speedup"] - 1 >= limit("P5", "gain_share_min") * gain_all, fmt_ci(s128)),
        check("P6", s64["ci95"][0] > limit("P6", "ci_min") and s64["speedup"] >= limit("P6", "speedup_min"), fmt_ci(s64)),
        check("P7", all(v <= limit("P7", "select_ms_max") for v in select.values()), select),
        check("P8", all_["ci95"][0] > limit("P8", "ci_min"),
              fmt_ci(all_)),
    ]


def _gain_share(m_sub, m_all):
    gain_all = m_all["speedup"] - 1
    return (m_sub["speedup"] - 1) / gain_all if gain_all > 0 else float("nan")


def predictions_gen(rows, stats, suite):
    """P9-P12 (memory_llama) or P13-P15 (memory_code), docs/MEMORY_E2E_PREDICTIONS.vi.md."""
    s = lambda b, a, group=rows: ratio_ci(group, b, a)  # noqa: E731
    all_, s64 = s("fixed2_stop", "fixed2_stop+mem_all"), s("fixed2_stop", "fixed2_stop+mem_sim64")
    share = _gain_share(s64, all_)
    q_cut = 1 - stats["fixed2_stop+mem_all"]["q_calls"] / stats["fixed2_stop"]["q_calls"]
    if suite == "memory_llama":
        base = s("target_ar", "fixed2_stop")
        return [
            check("P9", all_["ci95"][0] > limit("P9", "ci_min") and all_["speedup"] >= limit("P9", "speedup_min"), fmt_ci(all_)),
            check("P10", s64["ci95"][0] > limit("P10", "ci_min") and share >= limit("P10", "gain_share_min"), f"{fmt_ci(s64)}; tỉ lệ lợi {share:.0%}"),
            check("P11", q_cut >= limit("P11", "q_cut_min"), f"{100 * q_cut:.1f}%"),
            check("P12", base["speedup"] >= limit("P12", "speedup_min"), fmt_ci(base)),
        ]
    by = {d: [r for r in rows if r["dataset"] == d] for d in ("humaneval", "mbpp")}
    he, mb = (s("fixed2_stop", "fixed2_stop+mem_all", by[d]) for d in ("humaneval", "mbpp"))
    return [
        check("P13", all_["ci95"][0] > limit("P13", "ci_min") and all_["speedup"] >= limit("P13", "speedup_min"), fmt_ci(all_)),
        check("P14", s64["ci95"][0] > limit("P14", "ci_min") and share >= limit("P14", "gain_share_min"), f"{fmt_ci(s64)}; tỉ lệ lợi {share:.0%}"),
        check("P15", mb["speedup"] > he["speedup"], f"MBPP {fmt_ci(mb)}; HumanEval {fmt_ci(he)}"),
    ]


def predictions_related(rows, stats):
    """P16-P18, docs/MEMORY_E2E_PREDICTIONS.vi.md."""
    s = lambda b, a: ratio_ci(rows, b, a)  # noqa: E731
    sfx = s("suffix_decoding", "suffix_decoding+mem_all")
    vs_sfx = s("suffix_decoding+mem_all", "fixed2_stop+mem_sim64")
    vs_rest = s("rest+mem_all", "fixed2_stop+mem_sim64")
    rep_ = s("fixed2_stop", "fixed2_stop+mem_all")
    return [
        check("P16", sfx["ci95"][0] > limit("P16", "ci_min"), fmt_ci(sfx)),
        check("P17", vs_sfx["ci95"][0] > limit("P17", "ci_min") and vs_rest["ci95"][0] > limit("P17", "ci_min"),
              f"vs SuffixDecoding+mem {fmt_ci(vs_sfx)}; vs REST+mem {fmt_ci(vs_rest)}"),
        check("P18", rep_["ci95"][0] > limit("P18", "ci_min") and limit("P18", "speedup_min") <= rep_["speedup"] <= limit("P18", "speedup_max"), fmt_ci(rep_)),
    ]


def predictions_cluster(rows, stats, suite):
    """P19-P25 (cluster_qwen / cluster_llama / cluster_code), docs/MEMORY_E2E_PREDICTIONS.vi.md: the 2-cluster memory
    against the base, the full corpus and the 64-document selection, run by run."""
    s = lambda b, a: ratio_ci(rows, b, a)  # noqa: E731
    base, cl = "fixed2_stop", "fixed2_stop+mem_cluster2"
    all_, s64, c2 = (s(base, f"{base}+{m}") for m in ("mem_all", "mem_sim64", "mem_cluster2"))
    vs_all, vs_64 = s(f"{base}+mem_all", cl), s(f"{base}+mem_sim64", cl)
    share = _gain_share(c2, all_)
    q = {a: stats[a]["q_calls"] for a in stats}
    q_cut = 1 - q[cl] / q[base]
    route = stats[cl]["select_ms_per_prompt"]
    exact = {a: stats[a]["exact_vs_target"] for a in stats}
    p25 = check("P25", route <= limit("P25", "route_ms_max") and all(abs(exact[a] - exact[base]) <= limit("P25", "match_delta_max") for a in exact if "+" in a),
                f"định tuyến {route} ms/câu; khớp {exact}")
    if suite == "cluster_qwen":
        return [
            check("P19", c2["ci95"][0] > limit("P19", "ci_min") and limit("P19", "speedup_min") <= c2["speedup"] <= limit("P19", "speedup_max") and q_cut >= limit("P19", "q_cut_min"),
                  f"{fmt_ci(c2)}; giảm Q {100 * q_cut:.1f}%"),
            check("P20", vs_all["speedup"] >= limit("P20", "speedup_min") and q[cl] <= limit("P20", "q_cost_ratio_max") * q[f"{base}+mem_all"],
                  f"{fmt_ci(vs_all)}; lượt Q {q[cl]} so với {q[f'{base}+mem_all']}"),
            check("P21", vs_64["ci95"][0] > limit("P21", "ci_min"), fmt_ci(vs_64)),
            p25]
    if suite == "cluster_llama":
        return [
            check("P22", c2["ci95"][0] > limit("P22", "ci_min") and c2["speedup"] >= limit("P22", "speedup_min") and share >= limit("P22", "gain_share_min"),
                  f"{fmt_ci(c2)}; tỉ lệ lợi {share:.0%}"),
            check("P23", q[cl] <= q[f"{base}+mem_all"] and vs_64["ci95"][0] > limit("P23", "ci_min"),
                  f"lượt Q {q[cl]} so với {q[f'{base}+mem_all']}; vs mem_sim64 {fmt_ci(vs_64)}"),
            p25]
    return [
        check("P24", c2["ci95"][0] > limit("P24", "ci_min") and limit("P24", "gain_share_min") <= share <= limit("P24", "gain_share_max") and q[cl] > q[f"{base}+mem_all"],
              f"{fmt_ci(c2)}; tỉ lệ lợi {share:.0%}; lượt Q {q[cl]} so với {q[f'{base}+mem_all']}"),
        p25]


def build(path):
    manifest, rows = load(path)
    arms = manifest["arms"]
    pairs = SUITES[manifest["suite"]][1]
    domains = tuple(dict.fromkeys(p["dataset"] for p in manifest["prompts"])) or DOMAINS
    groups = {"all": rows, **{d: [r for r in rows if r["dataset"] == d] for d in domains}}
    result = dict(completed=len(rows), planned=len(manifest["prompts"]), groups={})
    for name, group in groups.items():
        if group:
            result["groups"][name] = dict(arms={a: arm_stats(group, a) for a in arms},
                                          contrasts={f"{a}_vs_{b}": ratio_ci(group, b, a) for b, a in pairs})
    stats = result["groups"]["all"]["arms"]
    suite = manifest["suite"]
    judges = {"memory_sel": predictions_sel, "memory_llama": lambda r, t: predictions_gen(r, t, "memory_llama"),
              "memory_code": lambda r, t: predictions_gen(r, t, "memory_code"), "related_mem": predictions_related,
              **{c: (lambda r, t, c=c: predictions_cluster(r, t, c)) for c in ("cluster_qwen", "cluster_llama",
                                                                                "cluster_code")}}
    judge = judges.get(suite, predictions)
    result["predictions"] = judge(rows, stats) if (
        len(rows) == len(manifest["prompts"]) and not manifest.get("smoke")
    ) else []
    md = [f"# E2E bộ nhớ online: {len(rows)}/{len(manifest['prompts'])} câu (revision {manifest['revision'][:10]})", "",
          f"Suite `{suite}`, họ model {manifest.get('family', 'qwen')}, workload {manifest.get('workload', 'math')}. "
          f"Corpus: {manifest['baselines']['memory']['documents']} output "
          f"({', '.join(manifest['baselines']['memory']['domains'])}; {manifest['baselines']['memory']['corpus']}).", "",
          "| Cấu hình | tok/s | Lượt Q/token | Lượt P/token | Chọn bộ nhớ ms/câu | Cập nhật ms/câu | Khớp P |",
          "|---|---|---|---|---|---|---|"]
    for a in arms:
        t = stats[a]
        md.append(f"| {a} | {t['tok_per_s']} | {t['q_calls_per_token']} | {t['p_calls_per_token']} | "
                  f"{t['select_ms_per_prompt']} | {t['index_update_ms_per_prompt']} | {t['exact_vs_target']}/{t['n']} |")
    md += ["", "| Cặp | Tất cả | CI block | " + " | ".join(LABELS.get(d, d) for d in domains) + " |",
           "|---|---|---|" + "---|" * len(domains)]
    for b, a in pairs:
        c = result["groups"]["all"]["contrasts"][f"{a}_vs_{b}"]
        cells = [fmt_ci(result["groups"][d]["contrasts"][f"{a}_vs_{b}"]) if d in result["groups"] else "—" for d in domains]
        md.append(f"| {a} vs {b} | {fmt_ci(c)} | [{c['ci95_block'][0]:.3f}; {c['ci95_block'][1]:.3f}] | "
                  + " | ".join(cells) + " |")
    if result["predictions"]:
        md += ["", "## Dự đoán đăng ký trước", "", "| ID | Dự đoán | Quan sát | Đứng |", "|---|---|---|---|"]
        md += [f"| {p['id']} | {p['prediction']} | {p['observed']} | {'có' if p['held'] else 'không'} |"
               for p in result["predictions"]]
    return result, "\n".join(md) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result, md = build(args.results)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output/"memory_e2e_analysis.json").write_text(
        json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8"
    )
    (args.output/"MEMORY_E2E_REPORT.md").write_text(md, encoding="utf-8")
    with ZipFile(args.output/"memory_e2e_analysis.zip", "w", ZIP_DEFLATED) as z:
        z.write(args.output/"memory_e2e_analysis.json", "memory_e2e_analysis.json")
        z.write(args.output/"MEMORY_E2E_REPORT.md", "MEMORY_E2E_REPORT.md")
    print(md, flush=True)


if __name__ == "__main__":
    main()
