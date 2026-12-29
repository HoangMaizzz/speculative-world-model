"""Score Kaggle sessions 14 and 15 (mimir_packs.py).  usage: mimir_score11.py RESULTS --out DIR

RESULTS: the zip or folder of a session; every package in it is scored by itself, and arms are compared only within a package.
Speed ratio a / b = total ms per output token of b over that of a, everything included; 95% intervals: paired bootstrap over prompts,
stratified by dataset, 10,000 draws. Files: scores.json, report.md, per_prompt.csv, per_round.jsonl (arms with selection: draft, policy drawn,
p, V, and E = calls without a tree where the draw is on time).

Checks before any speed is read: the draw follows its formula and what it adds up stays within the bound of the best policy; arms with one
guide write the same drafts and need the same target calls; output equal to the target's up to near ties. Verdicts need every prompt."""

import argparse
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))

from mimir_packs import ARMS, PUBLIC, SAME, SUFFIX, known_targets
from mimir_score import TARGET, export, interval, largest_gap, load, table
from mimir_score3 import Units, ci
from mimir_score9 import same_drafts
from mimir_selection import bound, losses, probabilities, widest
from mimir_session import RECYCLING

FULL = dict(A=300, L=200, B=300, C=300)
TITLES = dict(A="Gói A: thêm bộ nhớ vào bộ giải mã đang thiếu nó", L="Kịch bản 10 trên T4: Llama, 200 câu toán", B="Gói B: giá của bảo đảm", C="Gói C: bộ nhớ có hại")
REAL = ("output của model khác", "mã cũ", "định dạng khác")
NAMES = dict(
    A={"A1": "Drafter không bộ nhớ", "A2": "+ bộ nhớ hữu ích, tinh chỉnh tay chạy một mình", "A3": "+ bộ nhớ hữu ích, **MimirDraft**",
       "A4": "+ chỉ 4 nguồn vô ích, tinh chỉnh tay chạy một mình", "A5": "+ chỉ 4 nguồn vô ích, **MimirDraft**", "A6": "Tinh chỉnh tay, bỏ kho và output các câu trước",
       "A7": "+ kho và output các câu trước, chạy một mình", "A8": "+ kho và output các câu trước, **MimirDraft**", "A9": "+ 4 nguồn vô ích, chạy một mình", "A10": "+ 4 nguồn vô ích, **MimirDraft**"},
    L={TARGET: "Target một mình", SUFFIX: "SuffixDecoding + cùng kho", RECYCLING: "Token Recycling", "nomem": "Cùng drafter, không bộ nhớ", "tuned_cost": "Cố định tinh chỉnh, luật chi phí",
       "select": "**MimirDraft**", "select_bare": "**MimirDraft**, bỏ kho và output các câu trước", "tuned_noisy": "Cố định tinh chỉnh, thêm 4 nguồn vô ích", "select_noisy": "**MimirDraft**, thêm 4 nguồn vô ích"},
    B={"B1": "Chi phí đo khi chạy, hedge trong cây (như cũ)", "B2": "Như B1, thêm bộ nhớ ở target", "B3": "Chi phí đo khi chạy, hedge đọc từ chuỗi", "B4": "Hằng số, hedge trong cây",
       "B5": "Hằng số, hedge đọc từ chuỗi", "B6": "κ theo văn bản, hedge đọc từ chuỗi", "B7": "Như B6, thêm bộ nhớ ở target", "B8": "Learned weights + 4 nguồn vô ích, luật như B1",
       "B9": "Learned weights + điểm cố định, luật như B5", "B10": "**MimirDraft**, luật như B6", "B11": "**MimirDraft**, luật như B7"},
    C={"C0": "Tinh chỉnh tay, kho thường", "C1": "Tinh chỉnh tay + 4 nguồn vô ích", "C2": "**MimirDraft**, tham chiếu là C1",
       **{f"C{3+k}": f"Tinh chỉnh tay + {x}" for k, x in enumerate(REAL)}, **{f"C{6+k}": f"**MimirDraft** + {x}" for k, x in enumerate(REAL)}})
PAIRS = dict(
    A=(("A2", "A1"), ("A3", "A1"), ("A4", "A1"), ("A5", "A1"), ("A7", "A6"), ("A8", "A6"), ("A9", "A6"), ("A10", "A6"), ("A2", "A3"), ("A5", "A4"), ("A10", "A9"), ("A7", "A2")),
    L=(("select", TARGET), ("select", SUFFIX), ("select", RECYCLING), ("select", "nomem"), ("select", "tuned_cost"), ("select", "select_bare"), ("select_bare", SUFFIX), ("select_bare", RECYCLING),
       ("select_noisy", "tuned_noisy"), ("select_noisy", "select"), ("nomem", TARGET)),
    B=(("B2", "B1"), ("B3", "B1"), ("B4", "B1"), ("B5", "B1"), ("B6", "B5"), ("B7", "B5"), ("B7", "B6"), ("B7", "B2"), ("B8", "B1"), ("B9", "B5"), ("B10", "B6"), ("B11", "B7"), ("B11", "B10"), ("B11", "B5"), ("B11", "B1")),
    C=(("C1", "C0"), ("C2", "C1"), ("C2", "C0"), *((f"C{3+k}", "C0") for k in range(3)), *((f"C{6+k}", f"C{3+k}") for k in range(3)), *((f"C{6+k}", "C0") for k in range(3))))


def key(a, b):
    return f"{a} / {b}"


def draw(rows, arm, cfg):
    """the draw of one arm, recomputed from its log"""
    names, reach = list(cfg.policies), widest(cfg.call_ms)
    totals, spread, mean, paid, calls, drawn, ms, wrong = [0.] * len(names), 0., 0., 0., [0] * len(names), [0] * len(names), [0., 0., 0.], 0
    for r in rows:
        for x in r["runs"][arm]["rounds"]:
            p, loss = probabilities(totals, spread, reach), losses(x["V"], x.get("E", [0] * len(names)), cfg.call_ms)
            wrong += max(abs(a - b) for a, b in zip(p, x["p"], strict=True)) > 2e-6
            mean, paid = mean + sum(a * b for a, b in zip(p, loss)), paid + loss[x["policy"]]
            calls, drawn[x["policy"]] = [c + v for c, v in zip(calls, x["V"])], drawn[x["policy"]] + 1
            ms = [ms[0] + x["replay_ms"], ms[1] + x["wait_ms"], max(ms[2], x["wait_ms"])]
            totals, spread = [c + v for c, v in zip(totals, loss)], spread + (max(loss) - min(loss)) ** 2
    best, n, limit = min(totals), sum(drawn), bound(len(names), spread, reach)
    return dict(policies=names, guide=cfg.guide, rounds=n, calls=dict(zip(names, calls)), best=names[totals.index(best)], above_best_pct=dict(made=round(100 * (paid / best - 1), 3), expected=round(100 * (mean / best - 1), 3)),
                bound_pct=round(100 * limit / best, 3), within_bound=mean - best <= limit * (1 + 1e-9), probabilities_differ=wrong, drawn_share={k: round(d / n, 4) for k, d in zip(names, drawn)},
                replay_ms=round(ms[0] / n, 3), wait_ms=round(ms[1] / n, 4), longest_wait_ms=round(ms[2], 2))


def summary(name, rows, gold):
    units = Units(rows, name)
    parts = {"all": None} | {g: [g] for g in dict.fromkeys(units.group)}
    pairs = {g: {key(a, b): units.pair(a, b, only) for a, b in PAIRS[name]} for g, only in parts.items()}
    ours = [a for a in ARMS[name]]

    def per_token(a, field):
        return units.total(a, field), units.total(a, "tokens")
    calls = {}
    for guide, *others in SAME[name]:
        (r0, t0) = per_token(guide, "rounds")
        for a in others:
            r1, t1 = per_token(a, "rounds")
            calls[key(a, guide)] = interval(lambda v, r1=r1, t1=t1, r0=r0, t0=t0: 100 * ((v @ r1) / (v @ t1) / ((v @ r0) / (v @ t0)) - 1), units.w)
    return dict(prompts=len(rows), table=table(rows, gold), ratios={g: {k: v[0] for k, v in x.items()} for g, x in pairs.items()}, calls_saved_pct={k: v[1] for k, v in pairs["all"].items() if v[1]},
                tokens_per_draft={a: round(sum(len(x["draft"]) for r in rows for x in r["runs"][a]["rounds"]) / sum(len(r["runs"][a]["rounds"]) for r in rows), 3) for a in ours},
                target_build_ms={a: round(sum(r["runs"][a]["counts"].get("target_build_ms", 0.) for r in rows) / sum(r["runs"][a]["counts"]["rounds"] for r in rows), 3) for a in ours if ARMS[name][a].target_nodes},
                same_drafts={key(a, g[0]): same_drafts(rows, g[0], a) for g in SAME[name] for a in g[1:]}, target_calls_pct=calls,
                draws={a: draw(rows, a, c) for a, c in ARMS[name].items() if len(c.policies) > 1}, output_differences=largest_gap(rows, "outputs"), draft_differences=largest_gap(rows, "drafts"))


def verdicts(name, x):
    r, same = x["ratios"]["all"], x["same_drafts"]

    def inside(a, b, low, high):
        return low <= r[key(a, b)][0] <= high

    def lower(a, b):
        return r[key(a, b)][1]
    fine = not x["output_differences"]["above"] and not x["draft_differences"]["above"]
    drawn = all(v["within_bound"] and not v["probabilities_differ"] for v in x["draws"].values())
    if name == "A":
        guided = [key(a, "A1") for a in ("A3", "A5")] + [key(a, "A6") for a in ("A8", "A10")]
        return {"P198": inside("A3", "A1", 1.65, 1.82) and lower("A3", "A1") > 1, "P199": inside("A5", "A1", 1.04, 1.13) and lower("A5", "A1") > .99, "P200": inside("A2", "A1", 1.9, 2.08) and lower("A2", "A3") > 1.05,
                "P201": inside("A4", "A1", .98, 1.1), "P202": inside("A7", "A6", 1.06, 1.18) and lower("A7", "A6") > 1, "P203": inside("A8", "A6", 1.06, 1.18) and lower("A8", "A6") > 1,
                "P204": inside("A9", "A6", .9, 1.), "P205": inside("A10", "A6", .985, 1.05) and lower("A10", "A6") > .99,
                "P206": all(abs(x["target_calls_pct"][k][0]) <= .5 and same[k]["share"] >= .97 for k in guided), "P207": inside("A7", "A2", .99, 1.01),
                "P208": drawn and all(v["above_best_pct"]["made"] <= 1.5 for v in x["draws"].values()), "P209": fine}
    if name == "L":
        return {"P210": inside("select", RECYCLING, 1.62, 1.88) and min(lower("select", RECYCLING), lower("select", SUFFIX)) >= 1.05, "P211": inside("select", "nomem", 1.4, 1.8),
                "P212": inside("select_bare", RECYCLING, 1.42, 1.78) and lower("select_bare", RECYCLING) >= 1.05, "P213": inside("select", "tuned_cost", .95, 1.), "P214": lower("select_noisy", "tuned_noisy") > 1.03, "P215": fine and drawn}
    if name == "B":
        return {"P216": inside("B5", "B1", .955, .985), "P217": inside("B3", "B1", .965, 1.) and inside("B4", "B1", .965, 1.005), "P218": inside("B6", "B5", .99, 1.01), "P219": inside("B7", "B6", 1.005, 1.04),
                "P220": inside("B2", "B1", 1., 1.035), "P221": min(r[key("B10", "B6")][0], r[key("B11", "B7")][0]) >= .985 and max(r[key("B10", "B6")][0], r[key("B11", "B7")][0]) <= 1.01 and min(v["share"] for v in same.values()) >= .97,
                "P222": inside("B8", "B1", .95, 1.005), "P223": inside("B9", "B5", 1., 1.02), "P224": fine and drawn}
    return {"P225": inside("C1", "C0", .87, .93), "P226": inside("C2", "C1", 1.04, 1.12), "P227": all(r[key(f"C{k}", "C0")][0] >= .985 for k in (6, 7, 8)),
            "P228": all(.97 <= r[key(f"C{k}", "C0")][0] <= 1. for k in (3, 4, 5)), "P229": drawn and min(v["share"] for v in same.values()) >= .97, "P230": fine}


def score(name, rows, gold):
    x = summary(name, rows, gold)
    out = dict(result=x, verdicts={k: bool(v) for k, v in verdicts(name, x).items()} if len(rows) == FULL[name] else {})
    failed = [k for k, v in out["verdicts"].items() if not v]
    broken = x["output_differences"]["above"] or x["draft_differences"]["above"] or any(v["probabilities_differ"] or not v["within_bound"] for v in x["draws"].values())
    out["next"] = ("Kiểm code trước khi dùng số liệu: có chỗ lệch không phải hòa điểm, hoặc phép rút không đúng công thức." if broken else
                   "Không đạt: " + ", ".join(failed) + "." if failed else "Mọi dự đoán đều đứng." if out["verdicts"] else "Gói chưa đủ câu, chưa chấm dự đoán.")
    return out


def label(name, arm):
    text = NAMES[name].get(arm, arm)
    return f"{arm}. {text}" if arm[0] in "ABC" and arm[1:].isdigit() else text


def markdown(name, s, manifest):
    x = s["result"]
    lines = [f"# {TITLES[name]}", "", s["next"], "", f"{x['prompts']}/{FULL[name]} câu, W = 64."]
    if manifest.get("costs"):
        lines += ["", "| Hằng số | ms mỗi lượt drafter | ms mỗi lượt target | token mỗi giây | một lượt đáng giá (token) |", "|---|---|---|---|---|"]
        lines += [f"| {n} | {c['q_ms']:.2f} | {c.get('p_ms', 0):.1f} | {1000 * c['rate']:.2f} | {c['q_ms'] * c['rate']:.2f} |" for n, c in manifest["costs"].items()]
    if manifest.get("target_nodes"):
        lines += ["", f"Số nút thêm ở target, chọn trên câu ngoài holdout: {manifest['target_nodes']}."]
    lines += ["", "| Cấu hình | token/giây | lượt drafter /100 | lượt target /100 | token mỗi bản nháp | tỉ trọng drafter | khớp target |", "|---|---|---|---|---|---|---|"]
    for a in NAMES[name]:
        v = x["table"].get(a)
        if v:
            q = v["drafter_calls_per_100"] > 0
            lines.append(f"| {label(name, a)} | " + " | ".join(map(str, [v["tokens_per_second"], v["drafter_calls_per_100"] if q else "–", v["target_calls_per_100"], x["tokens_per_draft"].get(a, "–"), v["drafter_time_share"] if q else "–", v["same_output_as_target"]])) + " |")
    groups = list(x["ratios"])
    lines += ["", "Tỉ số tốc độ, CI 95%:", "", "| A nhanh hơn B | " + " | ".join(groups) + " |", "|---" * (len(groups) + 1) + "|"]
    lines += [f"| {a} / {b} | " + " | ".join(ci(x["ratios"][g][key(a, b)]) for g in groups) + " |" for a, b in PAIRS[name]]
    if x["same_drafts"]:
        lines += ["", "| Cùng tham chiếu | vòng có bản nháp giống hệt | lượt target mỗi token (%) |", "|---|---|---|"]
        lines += [f"| {k} | {v['same']}/{v['rounds']} ({100 * v['share']:.2f}%) | {ci(x['target_calls_pct'][k], 2)} |" for k, v in x["same_drafts"].items()]
    if x["draws"]:
        lines += ["", "| Selection | chính sách tốt nhất | hơn tốt nhất (%) | cận (%) | rút nhiều nhất | phát lại, chờ (ms/vòng) |", "|---|---|---|---|---|---|"]
        for a, v in x["draws"].items():
            top = max(v["drawn_share"], key=v["drawn_share"].get)
            lines.append(f"| {label(name, a)} | {v['best']} | {v['above_best_pct']['made']} | {v['bound_pct']}{'' if v['within_bound'] else ' VI PHẠM'} | {top} ({v['drawn_share'][top]}) | {v['replay_ms']}, {v['wait_ms']} |")
    if x["target_build_ms"]:
        lines += ["", f"Dựng cây ở target, ms mỗi vòng (đã tính vào thời gian): {x['target_build_ms']}."]
    lines += ["", f"Lệch output so với target: {x['output_differences']['differences']} chỗ, chênh logit lớn nhất {x['output_differences']['largest']}. Lệch bản nháp: chênh logit lớn nhất {x['draft_differences']['largest']}.", ""]
    if s["verdicts"]:
        lines += ["| Dự đoán | Kết quả |", "|---|---|"] + [f"| {k} | {'đứng' if v else 'hỏng'} |" for k, v in s["verdicts"].items()]
    return "\n".join(lines) + "\n"


def write_rounds(phases, out):
    with (out/"per_round.jsonl").open("w") as f:
        for name, rows in phases.items():
            for r in rows:
                for arm, cfg in ARMS[name].items():
                    for i, x in enumerate(r["runs"][arm]["rounds"] if len(cfg.policies) > 1 else ()):
                        f.write(json.dumps(dict(pack=name, prompt=r["id"], arm=arm, round=i) | {k: x[k] for k in ("offset", "draft", "main_accepted", "q_packets", "policy", "p", "V", "E", "replay_ms", "wait_ms") if k in x}) + "\n")
    with (out/"per_prompt.csv").open(newline="") as f:
        lines = list(csv.DictReader(f))
    with (out/"per_prompt.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, [*lines[0], "policies"])
        w.writeheader()
        w.writerows(x | dict(policies=" ".join(ARMS[x["test"]][x["arm"]].policies) if x["arm"] in ARMS[x["test"]] else "") for x in lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    phases, manifest = load(args.results, tuple(ARMS))
    phases = {n: rows for n, rows in phases.items() if rows}
    if not phases:
        raise SystemExit("No finished prompt yet")
    args.out.mkdir(parents=True, exist_ok=True)
    scores, report, gold = {}, [], {}
    for name, rows in phases.items():
        own = {r["id"]: list(r["runs"][TARGET]["tokens"]) for r in rows if TARGET in r["runs"]} or known_targets()
        gold |= own
        scores[name] = score(name, rows, own)
        report.append(markdown(name, scores[name], manifest["packs"].get(name, {})))
    (args.out/"scores.json").write_text(json.dumps(scores, indent=1, ensure_ascii=False) + "\n")
    (args.out/"report.md").write_text("\n".join(report))
    export(phases, args.out, gold)
    write_rounds(phases, args.out)
    print("\n".join(report))


if __name__ == "__main__":
    main()
