"""Report for the E2E memory suite (benchmark_full_eval.py --suite memory) with the pre-registered checks of
docs/MEMORY_E2E_PREDICTIONS.vi.md. Speedup = total base wall time / total arm wall time on the same prompts,
95% CI by prompt bootstrap stratified by domain (and a 10-prompt block bootstrap)."""

import argparse
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from benchmark_full_eval import SUITES
from full_eval_report import fmt_ci, load, ratio_ci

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


def check(name, text, ok, value):
    return dict(id=name, prediction=text, held=bool(ok), observed=value)


def predictions(rows, stats):
    s = lambda b, a: ratio_ci(rows, b, a)  # noqa: E731
    q_cut = lambda b, a: 1 - stats[a]["q_calls"] / stats[b]["q_calls"]  # noqa: E731
    m1 = s("fixed2_stop", "fixed2_stop+mem_all")
    m2 = q_cut("fuse_stop", "fuse_stop+mem_all")
    m3 = s("fixed2_stop", "fixed2_stop+mem_sim128")
    gain_all, gain_sim = m1["speedup"] - 1, m3["speedup"] - 1
    exact = {a: stats[a]["exact_vs_target"] for a in stats}
    return [
        check("P1", "fixed2_stop+mem_all nhanh hơn fixed2_stop: CI 95% > 1,00 và điểm ước lượng trong [1,03; 1,10]",
              m1["ci95"][0] > 1 and 1.03 <= m1["speedup"] <= 1.10, fmt_ci(m1)),
        check("P2", "fuse_stop+mem_all giảm lượt gọi Q 7–13% so với fuse_stop (replay dự đoán 10,3%)",
              0.07 <= m2 <= 0.13, f"{100 * m2:.1f}%"),
        check("P3", "fixed2_stop+mem_sim128 nhanh hơn fixed2_stop ít nhất 2% và giữ ≥ 60% mức lợi của mem_all",
              m3["speedup"] >= 1.02 and gain_all > 0 and gain_sim >= 0.6 * gain_all,
              f"{fmt_ci(m3)}; tỉ lệ lợi {gain_sim / gain_all:.0%}" if gain_all > 0 else fmt_ci(m3)),
        check("P4", "Bộ nhớ không đổi output: số câu khớp target của mỗi arm bộ nhớ lệch ≤ 5 so với arm gốc",
              all(abs(exact[a] - exact[a.split("+")[0]]) <= 5 for a in exact if "+" in a),
              {a: exact[a] for a in exact}),
    ]


def predictions_sel(rows, stats):
    s = lambda b, a: ratio_ci(rows, b, a)  # noqa: E731
    all_, s128, s64 = (s("fixed2_stop", f"fixed2_stop+{m}") for m in ("mem_all", "mem_sim128", "mem_sim64"))
    gain_all = all_["speedup"] - 1
    select = {a: stats[a]["select_ms_per_prompt"] for a in stats if "mem_sim" in a}
    return [
        check("P5", "fixed2_stop+mem_sim128 nhanh hơn fixed2_stop ≥ 5% (CI 95% > 1) và giữ ≥ 60% mức lợi của mem_all",
              s128["ci95"][0] > 1 and s128["speedup"] >= 1.05 and gain_all > 0
              and s128["speedup"] - 1 >= 0.6 * gain_all, fmt_ci(s128)),
        check("P6", "fixed2_stop+mem_sim64 nhanh hơn fixed2_stop ≥ 3% (CI 95% > 1)",
              s64["ci95"][0] > 1 and s64["speedup"] >= 1.03, fmt_ci(s64)),
        check("P7", "Chọn bộ nhớ tốn ≤ 10 ms mỗi câu", all(v <= 10 for v in select.values()), select),
        check("P8", "fixed2_stop+mem_all lặp lại kết quả lần trước (1,086×): CI 95% > 1,00", all_["ci95"][0] > 1,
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
            check("P9", "Llama: fixed2_stop+mem_all nhanh hơn fixed2_stop, CI 95% > 1,00 và điểm ước lượng ≥ 1,02",
                  all_["ci95"][0] > 1 and all_["speedup"] >= 1.02, fmt_ci(all_)),
            check("P10", "Llama: fixed2_stop+mem_sim64 nhanh hơn fixed2_stop (CI 95% > 1) và giữ ≥ 50% mức lợi của mem_all",
                  s64["ci95"][0] > 1 and share >= 0.5, f"{fmt_ci(s64)}; tỉ lệ lợi {share:.0%}"),
            check("P11", "Llama: mem_all giảm lượt gọi Q ≥ 7% so với fixed2_stop (Qwen: 11,6%)",
                  q_cut >= 0.07, f"{100 * q_cut:.1f}%"),
            check("P12", "Llama: fixed2_stop nhanh hơn target-only P ≥ 1,8× (phương pháp gốc tổng quát sang họ khác)",
                  base["speedup"] >= 1.8, fmt_ci(base)),
        ]
    by = {d: [r for r in rows if r["dataset"] == d] for d in ("humaneval", "mbpp")}
    he, mb = (s("fixed2_stop", "fixed2_stop+mem_all", by[d]) for d in ("humaneval", "mbpp"))
    return [
        check("P13", "Code: fixed2_stop+mem_all nhanh hơn fixed2_stop, CI 95% > 1,00 và điểm ước lượng ≥ 1,03",
              all_["ci95"][0] > 1 and all_["speedup"] >= 1.03, fmt_ci(all_)),
        check("P14", "Code: fixed2_stop+mem_sim64 nhanh hơn fixed2_stop (CI 95% > 1) và giữ ≥ 50% mức lợi của mem_all",
              s64["ci95"][0] > 1 and share >= 0.5, f"{fmt_ci(s64)}; tỉ lệ lợi {share:.0%}"),
        check("P15", "Code: lợi của mem_all trên MBPP lớn hơn trên HumanEval (corpus có MBPP ngoài test, cùng dạng đề)",
              mb["speedup"] > he["speedup"], f"MBPP {fmt_ci(mb)}; HumanEval {fmt_ci(he)}"),
    ]


def predictions_related(rows, stats):
    """P16-P18, docs/MEMORY_E2E_PREDICTIONS.vi.md."""
    s = lambda b, a: ratio_ci(rows, b, a)  # noqa: E731
    sfx = s("suffix_decoding", "suffix_decoding+mem_all")
    vs_sfx = s("suffix_decoding+mem_all", "fixed2_stop+mem_sim64")
    vs_rest = s("rest+mem_all", "fixed2_stop+mem_sim64")
    rep_ = s("fixed2_stop", "fixed2_stop+mem_all")
    return [
        check("P16", "SuffixDecoding cũng được lợi từ cùng corpus: suffix_decoding+mem_all nhanh hơn suffix_decoding (CI 95% > 1)",
              sfx["ci95"][0] > 1, fmt_ci(sfx)),
        check("P17", "fixed2_stop+mem_sim64 (64 tài liệu) nhanh hơn cả suffix_decoding+mem_all và rest+mem_all (toàn corpus), CI 95% > 1",
              vs_sfx["ci95"][0] > 1 and vs_rest["ci95"][0] > 1,
              f"vs SuffixDecoding+mem {fmt_ci(vs_sfx)}; vs REST+mem {fmt_ci(vs_rest)}"),
        check("P18", "fixed2_stop+mem_all lặp lại (1,084–1,086×): CI 95% > 1 và điểm ước lượng trong [1,06; 1,11]",
              rep_["ci95"][0] > 1 and 1.06 <= rep_["speedup"] <= 1.11, fmt_ci(rep_)),
    ]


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
              "memory_code": lambda r, t: predictions_gen(r, t, "memory_code"), "related_mem": predictions_related}
    judge = judges.get(suite, predictions)
    result["predictions"] = judge(rows, stats) if len(rows) == len(manifest["prompts"]) else []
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
    (args.output/"memory_e2e_analysis.json").write_text(json.dumps(result, indent=1, ensure_ascii=False))
    (args.output/"MEMORY_E2E_REPORT.md").write_text(md, encoding="utf-8")
    with ZipFile(args.output/"memory_e2e_analysis.zip", "w", ZIP_DEFLATED) as z:
        z.write(args.output/"memory_e2e_analysis.json", "memory_e2e_analysis.json")
        z.write(args.output/"MEMORY_E2E_REPORT.md", "MEMORY_E2E_REPORT.md")
    print(md, flush=True)


if __name__ == "__main__":
    main()
