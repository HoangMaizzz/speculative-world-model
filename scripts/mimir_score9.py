"""Score scenario 9 (Kaggle session 12, mimir_scenario9.py).  usage: mimir_score9.py RESULTS --out DIR

RESULTS: the zip or folder of the session. Speed ratio = total ms per output token of the other arm over that of `select64`, everything
included; 95% intervals: paired bootstrap over prompts, stratified by dataset, 10,000 draws. Arms are compared within one column (plain
store, or the store with four useless sources). Written besides scores.json and report.md: per_prompt.csv (with the column `sources`),
calls.jsonl (MimirDraft-L arms) and per_round.jsonl (selection arms: draft, policy drawn, probabilities, calls of every policy, replay and
waiting time).

Checks before any speed is read: drafts equal to those of the guide alone, by round; a policy replayed on its own drafts needs the calls it
made; calls averaged over the draw within the bound of the best policy (mimir_selection.bound); output equal to the target's up to near ties."""

import argparse
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))

from mimir_score import TARGET, export, interval, largest_gap, load, table
from mimir_score3 import Units, ci
from mimir_score5 import LABELS, rate
from mimir_scenario9 import GUIDE, MIMIR, PHASE, SAME, SUFFIX, SUFFIX_NOISE
from mimir_selection import KINDS, bound, probabilities

FULL, NOISE = 300, "_noise4"
COLUMNS = {"plain": (TARGET, SUFFIX, "nomem", GUIDE, "mimir64_fc", MIMIR), "noise": (SUFFIX_NOISE, GUIDE + NOISE, "mimir64_fc" + NOISE, MIMIR + NOISE)}
NAMES = LABELS | {"nomem": "Cùng drafter, không bộ nhớ", GUIDE: "Cố định tinh chỉnh (π0)", "mimir64_fc": "MimirDraft-L", MIMIR: "**MimirDraft (selection)**"}
NAMES |= {a + NOISE: NAMES[a] + ", thêm 4 nguồn vô ích" for a in (SUFFIX, GUIDE, "mimir64_fc", MIMIR)}
POLICIES = dict(fixed="cố định viết tay", bucket="bảng đếm", tuned="cố định tinh chỉnh", mimir="MimirDraft-L", mimirx="MimirDraft-L + điểm cố định")
LIMITS = dict(P178=(.97, 1.01), P179=1., P181=(1.5, 6.), P182=1.03, P183=1.45, P184=(1.5, 2.2), P185=(.98, 1.03), P187=4., P189=1.)
SHARE = .98


def same_drafts(rows, base, arm):
    """rounds of two arms that start after the same output: how many have the same draft"""
    rounds = same = 0
    for r in rows:
        a, b = r["runs"][base], r["runs"][arm]
        at = {x["offset"]: x["draft"] for x in b["rounds"]}
        for x in a["rounds"]:
            o = x["offset"]
            if o in at and a["tokens"][:o] == b["tokens"][:o]:
                rounds, same = rounds + 1, same + (at[o] == x["draft"])
    return dict(rounds=rounds, same=same, share=round(same / max(rounds, 1), 4))


def selection(rows, arm):
    """the draw of one selection arm, recomputed from its log"""
    names = KINDS if len(rows[0]["runs"][arm]["rounds"][0]["V"]) == len(KINDS) else tuple(k + "+" for k in KINDS) + KINDS
    totals, spread, mean, made, drawn, ms = [0] * len(names), 0, 0., 0, [0] * len(names), [0., 0., 0.]
    wrong = 0
    for r in rows:
        run = r["runs"][arm]
        for x in run["rounds"]:
            p, V = probabilities(totals, spread), x["V"]
            wrong += max(abs(a - b) for a, b in zip(p, x["p"], strict=True)) > 2e-6
            mean += sum(a * b for a, b in zip(p, V))
            made, drawn[x["policy"]] = made + x["q_packets"], drawn[x["policy"]] + 1
            ms = [ms[0] + x["replay_ms"], ms[1] + x["wait_ms"], max(ms[2], x["wait_ms"])]
            totals, spread = [c + v for c, v in zip(totals, V)], spread + (max(V) - min(V)) ** 2
    best, n = min(totals), sum(drawn)
    limit = bound(len(names), spread)
    return dict(policies=len(names), rounds=n, calls=dict(zip(names, totals)), best=names[totals.index(best)], made=made, expected=round(mean, 1),
                above_best_pct=dict(made=round(100 * (made / best - 1), 3), expected=round(100 * (mean / best - 1), 3)),
                bound=round(limit, 1), bound_pct=round(100 * limit / best, 3), within_bound=mean - best <= limit + 1e-6, probabilities_differ=wrong,
                drawn_share={k: round(d / n, 4) for k, d in zip(names, drawn)}, replay_ms=round(ms[0] / n, 3), wait_ms=round(ms[1] / n, 4), longest_wait_ms=round(ms[2], 2))


def summary(rows):
    units = Units(rows, PHASE)
    parts = {"all": None} | {g: [g] for g in dict.fromkeys(units.group)}
    t = table(rows, {r["id"]: list(r["runs"][TARGET]["tokens"]) for r in rows})
    ratios, saved = {}, {}
    for column, arms in COLUMNS.items():
        ours = arms[-1]
        pairs = {g: {a: units.pair(ours, a, only) for a in arms[:-1]} for g, only in parts.items()}
        ratios[column] = {g: {a: v[0] for a, v in x.items()} for g, x in pairs.items()}
        saved[column] = {a: v[1] for a, v in pairs["all"].items() if v[1]}
    more = {}
    for a in (SUFFIX, GUIDE, "mimir64_fc", MIMIR):         # what the useless sources cost each arm
        time, calls = units.pair(a, a + NOISE)
        more[a] = dict(time=time, calls_pct=interval(lambda v, a=a: 100 * (calls_rate(units, a + NOISE)(v) / calls_rate(units, a)(v) - 1), units.w) if calls else None)
    own = dict(guide_alone=sum(r["runs"][GUIDE]["counts"]["draft_forwards"] for r in rows), replayed=sum(x["V"][KINDS.index("tuned")] for r in rows for x in r["runs"][MIMIR]["rounds"]))
    own["difference_pct"] = round(100 * (own["replayed"] / own["guide_alone"] - 1), 3)
    return dict(prompts=len(rows), table=t, over_target={a: interval(lambda v, a=a: rate(units, TARGET)(v) / rate(units, a)(v), units.w) for c in COLUMNS.values() for a in c if a != TARGET},
                ratios=ratios, calls_saved_pct=saved, useless_sources=more, learned_vs_guide=units.pair("mimir64_fc", GUIDE)[0], same_drafts={a: same_drafts(rows, GUIDE, a) for a in SAME[1:]},
                selection={a: selection(rows, a) for a in (MIMIR, MIMIR + NOISE)}, guide_calls=own,
                output_differences=largest_gap(rows, "outputs"), draft_differences=largest_gap(rows, "drafts"))


def calls_rate(units, arm):
    calls, tokens = units.total(arm, "draft_forwards"), units.total(arm, "tokens")
    return lambda v: (v @ calls) / (v @ tokens)


def verdicts(x):
    r, n, s, u = x["ratios"]["plain"]["all"], x["ratios"]["noise"]["all"], x["selection"], x["useless_sources"]

    def inside(value, limits):
        return limits[0] <= value <= limits[1]
    return {"P178": inside(r[GUIDE][0], LIMITS["P178"]), "P179": all(v["within_bound"] and v["above_best_pct"]["made"] <= LIMITS["P179"] for v in s.values()),
            "P180": min(v["share"] for v in x["same_drafts"].values()) >= SHARE and not x["draft_differences"]["above"],
            "P181": u[MIMIR]["calls_pct"][0] <= LIMITS["P181"][0] and u[GUIDE]["calls_pct"][0] >= LIMITS["P181"][1],
            "P182": n[GUIDE + NOISE][1] > LIMITS["P182"], "P183": r[SUFFIX][1] > LIMITS["P183"], "P184": inside(r["nomem"][0], LIMITS["P184"]),
            "P185": inside(x["learned_vs_guide"][0], LIMITS["P185"]), "P186": not x["output_differences"]["above"],
            "P187": u["mimir64_fc"]["calls_pct"][0] <= LIMITS["P187"], "P188": abs(x["guide_calls"]["difference_pct"]) < .5,
            "P189": s[MIMIR]["wait_ms"] < LIMITS["P189"]}


def score(rows):
    x = summary(rows)
    out = dict(result=x, verdicts={k: bool(v) for k, v in verdicts(x).items()} if len(rows) == FULL else {})
    failed = [k for k, v in out["verdicts"].items() if not v]
    broken = x["output_differences"]["above"] or x["draft_differences"]["above"] or any(v["probabilities_differ"] or not v["within_bound"] for v in x["selection"].values())
    out["next"] = ("Kiểm code trước khi dùng số liệu: có chỗ lệch không phải hòa điểm, hoặc phép rút không đúng công thức." if broken else
                   "Không đạt: " + ", ".join(failed) + "." if failed else "Mọi dự đoán đều đứng." if out["verdicts"] else "Phiên chưa đủ câu, chưa chấm dự đoán.")
    return out


def markdown(s, manifest):
    x = s["result"]
    lines = ["# Kịch bản 9: selection và reference rule trên GPU", "", s["next"], "", f"Qwen 1.5B → 7B, {x['prompts']}/{FULL} câu holdout, W = 64."]
    if "costs" in manifest:
        lines += ["", f"Chi phí đóng băng: {manifest['costs']['q_ms']:.2f} ms mỗi lượt drafter, {1000 * manifest['costs']['rate']:.2f} token mỗi giây."]
    for column, arms in COLUMNS.items():
        ours = arms[-1]
        lines += ["", "## " + ("Kho thường" if column == "plain" else "Thêm 4 nguồn vô ích"), "",
                  "| Cấu hình | token/giây | so với target | lượt drafter /100 | lượt target /100 | tỉ trọng drafter | khớp target | MimirDraft nhanh hơn, CI 95% |", "|---" * 8 + "|"]
        for a in arms:
            v, q = x["table"][a], x["table"][a]["drafter_calls_per_100"] > 0
            cells = [v["tokens_per_second"], ci(x["over_target"][a], 2) if a != TARGET else "1", v["drafter_calls_per_100"] if q else "–", v["target_calls_per_100"], v["drafter_time_share"] if q else "–",
                     v["same_output_as_target"], ci(x["ratios"][column]["all"][a]) if a != ours else "–"]
            lines.append(f"| {NAMES[a]} | " + " | ".join(map(str, cells)) + " |")
        r = x["ratios"][column]
        lines += ["", "| Nhóm | " + " | ".join(NAMES[a] for a in r["all"]) + " |", "|---" * (len(r["all"]) + 1) + "|"] + [f"| {g} | " + " | ".join(ci(v) for v in y.values()) + " |" for g, y in r.items()]
    lines += ["", "## Bốn nguồn vô ích làm mỗi cấu hình", "", "| Cấu hình | chậm đi (lần) | thêm lượt drafter (%) |", "|---|---|---|"]
    lines += [f"| {NAMES[a]} | {ci(v['time'])} | {ci(v['calls_pct'], 1) if v['calls_pct'] else '–'} |" for a, v in x["useless_sources"].items()]
    lines += ["", "## Selection"]
    for a, v in x["selection"].items():
        lines += ["", f"{NAMES[a]}: {v['policies']} chính sách, {v['rounds']} vòng. Tốt nhất: {v['best']} ({v['calls'][v['best']]} lượt). Đã dùng {v['made']} lượt, hơn chính sách tốt nhất {v['above_best_pct']['made']}%; "
                  f"trung bình theo phép rút hơn {v['above_best_pct']['expected']}%, cận {v['bound_pct']}% ({'đúng' if v['within_bound'] else 'VI PHẠM'}). "
                  f"Phát lại {v['replay_ms']} ms mỗi vòng, target phải chờ {v['wait_ms']} ms (lâu nhất {v['longest_wait_ms']} ms).",
                  "", "| Chính sách | lượt drafter nếu dùng một mình | tỉ lệ được rút |", "|---|---|---|"]
        lines += [f"| {POLICIES[k.rstrip('+')]}{', có nguồn vô ích' if k.endswith('+') else ''} | {c} | {v['drawn_share'][k]} |" for k, c in v["calls"].items()]
    lines += ["", "## Kiểm tra", ""]
    lines += [f"- Bản nháp giống π0 chạy một mình, {NAMES[a]}: {v['same']}/{v['rounds']} vòng ({100 * v['share']:.2f}%)." for a, v in x["same_drafts"].items()]
    lines += [f"- Phát lại π0 cho {x['guide_calls']['replayed']} lượt, π0 chạy một mình dùng {x['guide_calls']['guide_alone']} (lệch {x['guide_calls']['difference_pct']}%).",
              f"- Lệch output so với target: {x['output_differences']['differences']} chỗ, chênh logit lớn nhất {x['output_differences']['largest']}. Lệch bản nháp: chênh logit lớn nhất {x['draft_differences']['largest']}.", ""]
    if s["verdicts"]:
        lines += ["| Dự đoán | Kết quả |", "|---|---|"] + [f"| {k} | {'đứng' if v else 'hỏng'} |" for k, v in s["verdicts"].items()]
    return "\n".join(lines) + "\n"


def sources(arm):
    return "store+4 useless" if arm.endswith(NOISE) else "none" if arm in (TARGET, "nomem") else "store"


def write_rounds(rows, out, arms=(MIMIR, MIMIR + NOISE), sources=sources):
    with (out/"per_round.jsonl").open("w") as f:
        for r in rows:
            for arm in arms:
                for i, x in enumerate(r["runs"][arm]["rounds"]):
                    f.write(json.dumps(dict(prompt=r["id"], arm=arm, round=i) | {k: x[k] for k in ("offset", "draft", "main_accepted", "q_packets", "policy", "p", "V", "replay_ms", "wait_ms")}) + "\n")
    with (out/"per_prompt.csv").open(newline="") as f:
        lines = list(csv.DictReader(f))
    with (out/"per_prompt.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, [*lines[0], "sources"])
        w.writeheader()
        w.writerows(x | dict(sources=sources(x["arm"])) for x in lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    phases, manifest = load(args.results, (PHASE,))
    rows = phases[PHASE]
    if not rows:
        raise SystemExit("No finished prompt yet")
    args.out.mkdir(parents=True, exist_ok=True)
    result = score(rows)
    (args.out/"scores.json").write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n")
    (args.out/"report.md").write_text(markdown(result, manifest))
    export({PHASE: rows}, args.out, {None: []})
    write_rounds(rows, args.out)
    print(markdown(result, manifest))


if __name__ == "__main__":
    main()
