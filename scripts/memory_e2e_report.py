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
                ms_per_q_call=round(c("draft_ms") / c("draft_forwards"), 2) if c("draft_forwards") else 0.,
                draft_ms_per_token=round(c("draft_ms") / tokens, 2), verify_ms_per_token=round(c("verify_ms") / tokens, 2),
                wall_ms_per_token=round(c("wall_ms") / tokens, 2),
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
    p25 = check("P25", "Định tuyến cụm ≤ 1 ms mỗi câu và bộ nhớ không đổi output: số câu khớp target của mỗi arm bộ nhớ "
                "lệch ≤ 5 so với fixed2_stop", route <= 1 and all(abs(exact[a] - exact[base]) <= 5 for a in exact if "+" in a),
                f"định tuyến {route} ms/câu; khớp {exact}")
    if suite == "cluster_qwen":
        return [
            check("P19", "Qwen toán: mem_cluster2 nhanh hơn fixed2_stop, CI 95% > 1, điểm ước lượng trong [1,06; 1,12] "
                  "và giảm lượt Q ≥ 10% (replay 10,55%, GPU dự kiến ~12%)",
                  c2["ci95"][0] > 1 and 1.06 <= c2["speedup"] <= 1.12 and q_cut >= 0.10,
                  f"{fmt_ci(c2)}; giảm Q {100 * q_cut:.1f}%"),
            check("P20", "Qwen toán: 2 cụm không kém cả kho: mem_cluster2 so với mem_all có điểm ước lượng ≥ 0,99 và số lượt "
                  "Q không quá 1,01 lần của mem_all", vs_all["speedup"] >= 0.99 and q[cl] <= 1.01 * q[f"{base}+mem_all"],
                  f"{fmt_ci(vs_all)}; lượt Q {q[cl]} so với {q[f'{base}+mem_all']}"),
            check("P21", "Qwen toán: mem_cluster2 nhanh hơn mem_sim64, CI 95% > 1", vs_64["ci95"][0] > 1, fmt_ci(vs_64)),
            p25]
    if suite == "cluster_llama":
        return [
            check("P22", "Llama: mem_cluster2 nhanh hơn fixed2_stop (CI 95% > 1, điểm ước lượng ≥ 1,03) và giữ ≥ 80% mức lợi "
                  "của mem_all (P10 hỏng vì mem_sim64 chỉ giữ 37%)",
                  c2["ci95"][0] > 1 and c2["speedup"] >= 1.03 and share >= 0.8,
                  f"{fmt_ci(c2)}; tỉ lệ lợi {share:.0%}"),
            check("P23", "Llama: mem_cluster2 dùng không nhiều lượt Q hơn mem_all và nhanh hơn mem_sim64 (CI 95% > 1)",
                  q[cl] <= q[f"{base}+mem_all"] and vs_64["ci95"][0] > 1,
                  f"lượt Q {q[cl]} so với {q[f'{base}+mem_all']}; vs mem_sim64 {fmt_ci(vs_64)}"),
            p25]
    return [
        check("P24", "Code: mem_cluster2 nhanh hơn fixed2_stop (CI 95% > 1) và giữ 60–100% mức lợi của mem_all, nhưng "
              "dùng nhiều lượt Q hơn mem_all (dự đoán âm: trên code cả kho tốt nhất, replay 8,34% so với 9,08%)",
              c2["ci95"][0] > 1 and 0.6 <= share <= 1.0 and q[cl] > q[f"{base}+mem_all"],
              f"{fmt_ci(c2)}; tỉ lệ lợi {share:.0%}; lượt Q {q[cl]} so với {q[f'{base}+mem_all']}"),
        p25]


def predictions_placement(rows, stats):
    """P26-P33 (suite placement), docs/MEMORY_E2E_PREDICTIONS.vi.md: where memory sits (Ouroboros against the in-drafter
    tree), the 2x2 memory x stop rule, and the width check."""
    s = lambda b, a: ratio_ci(rows, b, a)  # noqa: E731
    t = lambda a, k: stats[a][k]  # noqa: E731
    f, fm, st, stm, m, w = ("fuse_only", "fuse_only+mem_all", "fuse_stop", "fuse_stop+mem_all", "fixed2_stop",
                            "fixed2_stop_w64")
    ms16 = t("ouro16_hist", "ms_per_q_call") / t(f, "ms_per_q_call")
    q16 = t("ouro16_hist", "q_calls_per_token") / t(f, "q_calls_per_token")
    p4 = t("ouro4_hist", "p_calls_per_token") / t(f, "p_calls_per_token")
    v4, v16 = s("ouro4_hist", m), s("ouro16_hist", m)
    width = s(m, w)
    q_w = 1 - t(w, "q_calls_per_token") / t(m, "q_calls_per_token")
    ms_w = t(w, "ms_per_q_call") - t(m, "ms_per_q_call")
    mem_free, mem_stop = s(f, fm), s(st, stm)
    q_free = 1 - t(fm, "q_calls_per_token") / t(f, "q_calls_per_token")
    p_free = t(fm, "p_calls_per_token") / t(f, "p_calls_per_token") - 1
    p_stop = 1 - t(stm, "p_calls_per_token") / t(st, "p_calls_per_token")
    ratio = mem_stop["speedup"] / mem_free["speedup"]
    exact = {a: stats[a]["exact_vs_target"] for a in stats}
    paired_arms = ((fm, f), (stm, st), (w, m))
    return [
        check("P26", "Cùng độ dài nháp 16: mỗi lượt Q của ouro16_hist tốn ≥ 1,25 lần fuse_only (lần cũ 52,5 so với "
              "36,6 ms, 1,43×)", ms16 >= 1.25,
              f"{t('ouro16_hist', 'ms_per_q_call')} so với {t(f, 'ms_per_q_call')} ms ({ms16:.2f}×)"),
        check("P27", "Cùng độ dài nháp 16: số lượt Q mỗi token của ouro16_hist bằng 0,90–1,25 lần fuse_only (chênh "
              "nằm ở chi phí mỗi lượt, không ở số lượt)", 0.90 <= q16 <= 1.25,
              f"{t('ouro16_hist', 'q_calls_per_token')} so với {t(f, 'q_calls_per_token')} ({q16:.2f}×)"),
        check("P28", "Nháp ngắn: ouro4_hist dùng ≥ 1,6 lần số lượt P mỗi token của fuse_only (Main: 0,178 so với 0,094)",
              p4 >= 1.6, f"{t('ouro4_hist', 'p_calls_per_token')} so với {t(f, 'p_calls_per_token')} ({p4:.2f}×)"),
        check("P29", "fixed2_stop nhanh hơn cả ouro4_hist và ouro16_hist: điểm ước lượng ≥ 1,40 và CI 95% > 1,30 "
              "(Main: 1,51× so với ouro4_hist)",
              all(c["speedup"] >= 1.40 and c["ci95"][0] > 1.30 for c in (v4, v16)),
              f"so với ouro4_hist {fmt_ci(v4)}; so với ouro16_hist {fmt_ci(v16)}"),
        check("P30", "Bề rộng: fixed2_stop_w64 so với fixed2_stop có điểm ước lượng trong [0,985; 1,013] (mô hình chi phí "
              "dự báo tối ưu ở W48–W64, chỉ hơn W32 1,1–1,3%)", 0.985 <= width["speedup"] <= 1.013, fmt_ci(width)),
        check("P31", "Bề rộng: W64 giảm lượt Q mỗi token 1–8% và làm mỗi lượt Q đắt thêm 0,5–3,0 ms so với W32",
              0.01 <= q_w <= 0.08 and 0.5 <= ms_w <= 3.0, f"giảm Q {100 * q_w:.1f}%; +{ms_w:.2f} ms/lượt Q"),
        check("P32", "Không luật dừng: fuse_only+mem_all nhanh hơn fuse_only, CI 95% > 1, điểm ước lượng trong [1,05; "
              "1,11]; lượt Q mỗi token giảm 10–15% (replay 12,3%); lượt P mỗi token lệch ≤ 1%",
              mem_free["ci95"][0] > 1 and 1.05 <= mem_free["speedup"] <= 1.11 and 0.10 <= q_free <= 0.15
              and abs(p_free) <= 0.01,
              f"{fmt_ci(mem_free)}; giảm Q {100 * q_free:.1f}%; lượt P {100 * p_free:+.2f}%"),
        check("P33", "Bộ nhớ × luật dừng là phân bổ lại, không cộng hưởng: lợi của bộ nhớ khi có dừng chia cho lợi khi "
              "không dừng nằm trong [0,96; 1,04], và có dừng thì bộ nhớ bớt 0,5–5% lượt P mỗi token (lần trước 2,2%); "
              "các arm bộ nhớ và W64 lệch ≤ 5 câu khớp target so với arm gốc",
              0.96 <= ratio <= 1.04 and 0.005 <= p_stop <= 0.05
              and all(abs(exact[a] - exact[b]) <= 5 for a, b in paired_arms),
              f"tỉ số {ratio:.3f} ({fmt_ci(mem_stop)} / {fmt_ci(mem_free)}); bớt P {100 * p_stop:.1f}%; khớp {exact}"),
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
              "memory_code": lambda r, t: predictions_gen(r, t, "memory_code"), "related_mem": predictions_related,
              **{c: (lambda r, t, c=c: predictions_cluster(r, t, c)) for c in ("cluster_qwen", "cluster_llama",
                                                                                "cluster_code")},
              "placement": predictions_placement}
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
    if suite == "placement":
        md += ["", "## Phân rã theo lượt gọi", "",
               "| Cấu hình | ms/token | ms drafter/token | ms target/token | Lượt Q/token | ms/lượt Q | Lượt P/token |",
               "|---|---|---|---|---|---|---|"]
        for a in arms:
            t = stats[a]
            md.append(f"| {a} | {t['wall_ms_per_token']} | {t['draft_ms_per_token']} | {t['verify_ms_per_token']} | "
                      f"{t['q_calls_per_token']} | {t['ms_per_q_call']} | {t['p_calls_per_token']} |")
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
