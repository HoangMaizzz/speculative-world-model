"""Score scenario 6 (MimirDraft sessions 9 and 10).  usage: mimir_score6.py RESULTS [RESULTS ...] --out DIR

RESULTS: the zip or folder of session 9 (300 holdout prompts), of session 10 (Llama, 200 math prompts), or of both. Predictions get a
verdict on the complete holdout session only; Llama gets the same tables. Ratios, intervals and files as in mimir_score5.py.

"Same drafts": the five arms whose stop rule and hedge see only the drafter's greedy chain must draft the same tokens after the same
text. Counted per round: rounds of two arms that start after identical output. A difference can only come from FP16 rounding, because
the trees put different numbers of nodes into one drafter call; where a token differs, the gap between the two logits is logged."""

import argparse
import json
from pathlib import Path

from mimir_score import TARGET, export, interval, largest_gap, table
from mimir_score3 import Units, ci
from mimir_score5 import LABELS, eagle_summary, rate, read
from mimir_session5 import PUBLIC, SUFFIX, SUFFIX_STORE

OURS, PLUS, TUNED, COST = "mimir64", "mimirx64", "tuned64", "mimir64_cost"
CHAIN = ("fixed64", TUNED, "bucket64_drafts", OURS, PLUS)
FULL = dict(holdout6=300, llama6=200)
TITLES = dict(holdout6="Qwen 1.5B → 7B, 300 câu holdout", llama6="Llama 1B → 8B, 200 câu toán")
NAMES = LABELS | {"fixed64": "Cố định 64", TUNED: "Cố định 64 tinh chỉnh", "bucket64_drafts": "Bảng đếm 64", OURS: "**MimirDraft 64**",
                  PLUS: "**MimirDraft 64 + điểm cố định**", COST: "MimirDraft 64, luật dừng cũ"}
FLOOR, SAME, CLOSE, SAVED, RULE = 1.3, .98, (.985, 1.015), (.5, 3.5), (1.01, 1.08)


def same_drafts(rows):
    """per arm against the first one: rounds after identical output, how many of them have the same draft; prompts equal in all arms"""
    out = {}
    for arm in CHAIN[1:]:
        rounds = same = 0
        for r in rows:
            a, b = r["runs"][CHAIN[0]], r["runs"][arm]
            at = {x["offset"]: x["draft"] for x in b["rounds"]}
            for x in a["rounds"]:
                o = x["offset"]
                if o in at and a["tokens"][:o] == b["tokens"][:o]:
                    rounds, same = rounds + 1, same + (at[o] == x["draft"])
        out[arm] = dict(rounds=rounds, same=same, share=round(same / max(rounds, 1), 4))
    everywhere = sum(not any(a in r["drafts"] for a in CHAIN) for r in rows)
    return dict(per_arm=out, prompts_with_equal_drafts=everywhere)


def summary(rows, setting):
    units = Units(rows, setting)
    parts = {"all": None} | {g: [g] for g in dict.fromkeys(units.group)}
    if setting == "holdout6":
        parts |= {"toán": ["math500", "gsm8k"], "code": ["humaneval", "mbpp"]}
    arms = list(dict.fromkeys(a for a in (TARGET, *PUBLIC, *CHAIN, COST) if a in rows[0]["runs"]))
    t = table(rows, {r["id"]: list(r["runs"][TARGET]["tokens"]) for r in rows})
    for a in arms:
        rounds, verify = units.total(a, "rounds").sum(), units.total(a, "verify_ms").sum()
        t[a]["ms_per_target_call"] = round(float(verify / rounds), 2) if rounds else None
    pairs = {ours: {part: {b: units.pair(ours, b, g) for b in arms if b != ours} for part, g in parts.items()} for ours in (OURS, PLUS)}
    public = [a for a in arms if a in PUBLIC]
    return dict(prompts=len(rows), table=t, over_target={a: interval(lambda v, a=a: rate(units, TARGET)(v) / rate(units, a)(v), units.w) for a in arms if a != TARGET},
                ratios={o: {p: {b: v[0] for b, v in x.items()} for p, x in d.items()} for o, d in pairs.items()},
                drafter_calls_saved_pct={o: {p: {b: v[1] for b, v in x.items() if v[1]} for p, x in d.items()} for o, d in pairs.items()},
                store_for_suffix_decoding=interval(lambda v: rate(units, SUFFIX)(v) / rate(units, SUFFIX_STORE)(v), units.w),
                strongest=min(public, key=lambda a: pairs[OURS]["all"][a][0][0]), same_drafts=same_drafts(rows),
                output_differences=largest_gap(rows, "outputs"), draft_differences=largest_gap(rows, "drafts"))


def verdicts(x):
    r, saved = {o: d["all"] for o, d in x["ratios"].items()}, {o: d["all"] for o, d in x["drafter_calls_saved_pct"].items()}
    old = 1 / r[OURS][COST][0]
    return {"P152": min(r[o][b][1] for o in (OURS, PLUS) for b in r[o] if b in PUBLIC) > FLOOR,
            "P153": CLOSE[0] < r[OURS][TUNED][1] and r[OURS][TUNED][2] < CLOSE[1],
            "P154": saved[PLUS][TUNED][1] > 0 and SAVED[0] <= saved[PLUS][TUNED][0] <= SAVED[1],
            "P155": RULE[0] <= old <= RULE[1],
            "P156": min(v["share"] for v in x["same_drafts"]["per_arm"].values()) >= SAME and not x["draft_differences"]["above"],
            "P157": r[OURS]["fixed64"][1] > 1 and r[OURS]["bucket64_drafts"][1] > 1,
            "P158": not x["output_differences"]["above"]}


def score(sessions):
    out = dict(settings={}, verdicts={})
    for s, (rows, eagle) in sessions.items():
        x = out["settings"][s] = summary(rows, s)
        if eagle:
            x["eagle3"] = eagle_summary(eagle)
        if s == "holdout6" and len(rows) == FULL[s]:
            out["verdicts"] = {k: bool(v) for k, v in verdicts(x).items()}
            low = min(v[1] for o in (OURS, PLUS) for b, v in x["ratios"][o]["all"].items() if b in PUBLIC)
            out["script_threshold"] = dict(lowest_bound_against_public=low, passed=bool(low > 1))
    above = [d for x in out["settings"].values() for part in ("output_differences", "draft_differences") for d in x[part]["above"]]
    failed = [k for k, v in out["verdicts"].items() if not v]
    out["next"] = ("Có chỗ lệch với chênh logit > 0,125: kiểm code trước khi dùng số liệu." if above else
                   "Không đạt: " + ", ".join(failed) + "." if failed else "Mọi dự đoán đều đứng." if out["verdicts"] else "Phiên holdout chưa đủ câu, chưa chấm dự đoán.")
    return out


def markdown(s):
    lines = ["# Kịch bản 6: MimirDraft 64 so với baseline công khai và bản cố định tinh chỉnh", "", s["next"], ""]
    if "script_threshold" in s:
        t = s["script_threshold"]
        lines += [f"Ngưỡng của kịch bản (cận dưới so với mọi baseline công khai > 1): {'đạt' if t['passed'] else 'không đạt'}, cận dưới nhỏ nhất {t['lowest_bound_against_public']}.", ""]
    for name, x in s["settings"].items():
        lines += [f"## {TITLES[name]} ({x['prompts']}/{FULL[name]} câu)", "",
                  "| Cấu hình | token/giây | so với target | lượt drafter /100 | lượt target /100 | tỉ trọng drafter | ms/lượt drafter | ms/lượt target | dựng cây, ms/lượt | học, ms/lượt | khớp target |", "|---" * 11 + "|"]
        for a, v in ((a, x["table"][a]) for a in (TARGET, *x["over_target"])):
            hf, q = a.startswith("hf_"), v["drafter_calls_per_100"] > 0
            cells = [v["tokens_per_second"], ci(x["over_target"][a], 2) if a != TARGET else "1", v["drafter_calls_per_100"] if q else "–", "–" if hf else v["target_calls_per_100"],
                     v["drafter_time_share"] if q else "–", v["ms_per_drafter_call"] if q else "–", v["ms_per_target_call"] or "–", v["build_ms_per_call"] if q else "–",
                     v["learn_ms_per_call"] if q else "–", v["same_output_as_target"]]
            lines.append(f"| {NAMES[a]} | " + " | ".join(map(str, cells)) + " |")
        for ours, parts in x["ratios"].items():
            lines += ["", f"{NAMES[ours]} nhanh hơn (lần), CI 95%:", "", "| Nhóm | " + " | ".join(NAMES[a] for a in parts["all"]) + " |", "|---" * (len(parts["all"]) + 1) + "|"]
            lines += [f"| {g} | " + " | ".join(ci(v) for v in r.values()) + " |" for g, r in parts.items()]
            lines += ["", "Lượt drafter bớt được (%): " + "; ".join(f"{NAMES[b]} {ci(v, 1)}" for b, v in x["drafter_calls_saved_pct"][ours]["all"].items()) + "."]
        d = x["same_drafts"]
        lines += ["", f"Baseline công khai mạnh nhất: {NAMES[x['strongest']]}. Cùng kho làm SuffixDecoding nhanh hơn {ci(x['store_for_suffix_decoding'])} lần.",
                  "", "Bản nháp giống `fixed64` ở các vòng bắt đầu sau cùng văn bản: " + "; ".join(f"{NAMES[a]} {v['same']}/{v['rounds']}" for a, v in d["per_arm"].items())
                  + f". Số câu cả năm cấu hình có bản nháp giống hệt: {d['prompts_with_equal_drafts']}/{x['prompts']}.",
                  "", f"Lệch output so với target: {x['output_differences']['differences']} chỗ, chênh logit lớn nhất {x['output_differences']['largest']}. "
                  f"Lệch bản nháp: chênh logit lớn nhất {x['draft_differences']['largest']}.", ""]
        if "eagle3" in x:
            e = x["eagle3"]
            lines += [f"**EAGLE-3** (cây {e['tree']}, {e['prompts']} câu không dùng để chọn cây): {ci(e['over_its_target'], 2)} lần so với target của nó. "
                      f"Mức tăng tốc của MimirDraft 64 gấp {ci(e['method']['ratio'])} lần mức của EAGLE-3.", ""]
    if s["verdicts"]:
        lines += ["| Dự đoán | Kết quả |", "|---|---|"] + [f"| {k} | {'đứng' if v else 'hỏng'} |" for k, v in s["verdicts"].items()]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    found = {}
    for source in args.results:
        setting, rows, _, eagle = read(source)
        assert setting in FULL and setting not in found, setting
        if rows:
            found[setting] = (rows, eagle)
    if not found:
        raise SystemExit("No finished prompt yet")
    args.out.mkdir(parents=True, exist_ok=True)
    result = score(found)
    (args.out/"scores.json").write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n")
    (args.out/"report.md").write_text(markdown(result))
    export({s: rows for s, (rows, _) in found.items()}, args.out, {None: []})
    print(markdown(result))


if __name__ == "__main__":
    main()
