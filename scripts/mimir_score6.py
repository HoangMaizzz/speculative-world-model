"""Score scenario 6 (MimirDraft sessions 9 to 11, and the GB10 run of mimir_gb10_main.py).  usage: mimir_score6.py RESULTS [RESULTS ...] --out DIR

RESULTS: the zip or folder of session 9 (300 holdout prompts), session 10 (Llama, 200 math prompts), session 11 (the holdout prompts with
the earlier stop rule), or several. Each complete session gets the verdicts of its own predictions; P147-P151 passed on the holdout in
session 8, so session 10 settles them, with mimir64_cost as the MimirDraft 64 they were written for. Ratios, intervals and files as in
mimir_score5.py. Policies are compared within one stop rule; a ratio across rules also measures the rule.
The GB10 run (holdout_gb10, llama_gb10) is read against the threshold of 28/12: lower bound >= 1.05 over the strongest published method.

"Same drafts": the five arms whose stop rule and hedge see only the drafter's greedy chain must draft the same tokens after the same
text. Counted per round: rounds of two arms that start after identical output. A difference can only come from FP16 rounding, because
the trees put different numbers of nodes into one drafter call; where a token differs, the gap between the two logits is logged."""

import argparse
import json
from pathlib import Path

import numpy as np

from mimir_score import TARGET, export, interval, largest_gap, table
from mimir_score3 import Units, ci
from mimir_score5 import DRIFT, EAGLE_FLOOR, EARLIER, LABELS, RECYCLING, eagle_summary, rate, read
from mimir_session5 import OLD, PUBLIC, SUFFIX, SUFFIX_STORE

OURS, PLUS, TUNED, COST = "mimir64", "mimirx64", "tuned64", "mimir64_cost"
FIXED_COST, TUNED_COST, PLUS_COST = "fixed64_cost", "tuned64_cost", "mimirx64_cost"
CHAIN = ("fixed64", TUNED, "bucket64_drafts", OURS, PLUS)
RULED = (OLD, FIXED_COST, TUNED_COST, COST, PLUS_COST)       # stop rule of sessions 1-8
DFLASH = "dflash"
PUBLISHED = (*PUBLIC, DFLASH)
FULL = dict(holdout6=300, llama6=200, holdout_cost=300, holdout_gb10=300, llama_gb10=200)
TITLES = dict(holdout6="Qwen 1.5B → 7B, 300 câu holdout", llama6="Llama 1B → 8B, 200 câu toán",
              holdout_cost="Qwen 1.5B → 7B, 300 câu holdout, luật dừng cũ",
              holdout_gb10="GB10, phần A: Qwen 1.5B → 7B, 300 câu holdout", llama_gb10="GB10, phần B: Llama 1B → 8B, 200 câu toán")
NAMES = LABELS | {DFLASH: "DFlash", "fixed64": "Cố định 64", TUNED: "Cố định 64 tinh chỉnh", "bucket64_drafts": "Bảng đếm 64", OURS: "**MimirDraft 64**",
                  PLUS: "**MimirDraft 64 + điểm cố định**", COST: "**MimirDraft 64**, luật dừng cũ",
                  FIXED_COST: "Cố định 64, luật dừng cũ", TUNED_COST: "Cố định 64 tinh chỉnh, luật dừng cũ", PLUS_COST: "**MimirDraft 64 + điểm cố định**, luật dừng cũ"}
FLOOR, SAME, CLOSE, SAVED, RULE = 1.3, .98, (.985, 1.015), (.5, 3.5), (1.01, 1.08)
RULE_LLAMA, PLUS_SPEED, REPEAT = (1.01, 1.10), (1., 1.025), (1.60, 1.69)
THRESHOLD, GB10_A, GB10_B, GB10_DFLASH, BLOCK = 1.05, (1.9, 2.5), 1.5, (1.05, 1.45), (3.4, 5.4)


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
    if "humaneval" in parts:
        parts |= {"toán": ["math500", "gsm8k"], "code": ["humaneval", "mbpp"]}
    arms = list(dict.fromkeys(a for a in (TARGET, *PUBLISHED, *CHAIN, *RULED) if a in rows[0]["runs"]))
    t = table(rows, {r["id"]: list(r["runs"][TARGET]["tokens"]) for r in rows})
    for a in arms:
        rounds, verify = units.total(a, "rounds").sum(), units.total(a, "verify_ms").sum()
        t[a]["ms_per_target_call"] = round(float(verify / rounds), 2) if rounds else None
    pairs = {ours: {part: {b: units.pair(ours, b, g) for b in arms if b != ours} for part, g in parts.items()} for ours in (OURS, PLUS, COST, PLUS_COST) if ours in arms}
    main = OURS if OURS in arms else COST
    public = [a for a in arms if a in PUBLISHED]
    out = dict(prompts=len(rows), table=t, over_target={a: interval(lambda v, a=a: rate(units, TARGET)(v) / rate(units, a)(v), units.w) for a in arms if a != TARGET},
                ratios={o: {p: {b: v[0] for b, v in x.items()} for p, x in d.items()} for o, d in pairs.items()},
                drafter_calls_saved_pct={o: {p: {b: v[1] for b, v in x.items() if v[1]} for p, x in d.items()} for o, d in pairs.items()},
                strongest=min(public, key=lambda a: pairs[main]["all"][a][0][0]),
                output_differences=largest_gap(rows, "outputs"), draft_differences=largest_gap(rows, "drafts"))
    if SUFFIX in arms:
        out["store_for_suffix_decoding"] = interval(lambda v: rate(units, SUFFIX)(v) / rate(units, SUFFIX_STORE)(v), units.w)
    if DFLASH in arms:
        tokens, rounds = units.total(DFLASH, "tokens"), units.total(DFLASH, "rounds")
        out["dflash_tokens_per_target_call"] = {part: round(float((tokens @ k) / (rounds @ k)), 3) for part, g in parts.items()
                                                for k in [np.isin(units.group, g).astype(float) if g else np.ones(len(units.group))]}
    if OURS in arms:
        out["same_drafts"] = same_drafts(rows)
    return out


def close(ratio):
    return CLOSE[0] < ratio[1] and ratio[2] < CLOSE[1]


def shared(x):
    return min(v["share"] for v in x["same_drafts"]["per_arm"].values()) >= SAME and not x["draft_differences"]["above"]


def lowest(r, arms):
    """the smallest lower bound of `arms` against a public baseline"""
    return min(r[o][b][1] for o in arms for b in r[o] if b in PUBLISHED)


def verdicts(setting, x):
    r, saved = {o: d["all"] for o, d in x["ratios"].items()}, {o: d["all"] for o, d in x["drafter_calls_saved_pct"].items()}
    clean = not x["output_differences"]["above"]
    if setting == "holdout6":
        return {"P152": lowest(r, (OURS, PLUS)) > FLOOR, "P153": close(r[OURS][TUNED]),
                "P154": saved[PLUS][TUNED][1] > 0 and SAVED[0] <= saved[PLUS][TUNED][0] <= SAVED[1],
                "P155": RULE[0] <= 1 / r[OURS][COST][0] <= RULE[1], "P156": shared(x),
                "P157": r[OURS]["fixed64"][1] > 1 and r[OURS]["bucket64_drafts"][1] > 1, "P158": clean}
    if setting == "holdout_cost":
        return {"P165": close(r[COST][TUNED_COST]), "P166": PLUS_SPEED[0] <= r[PLUS_COST][TUNED_COST][0] <= PLUS_SPEED[1],
                "P167": REPEAT[0] <= r[COST][SUFFIX_STORE][0] <= REPEAT[1], "P168": clean}
    if setting == "holdout_gb10":
        return {"P169": r[COST][SUFFIX_STORE][1] >= THRESHOLD, "P170": GB10_A[0] <= r[COST][SUFFIX_STORE][0] <= GB10_A[1], "P171": close(r[COST][TUNED_COST])}
    if setting == "llama_gb10":
        return {"P172": close(r[COST][TUNED_COST]), "P173": min(r[COST][a][1] for a in (SUFFIX_STORE, RECYCLING)) > GB10_B,
                "P174": GB10_DFLASH[0] <= r[COST][DFLASH][0] <= GB10_DFLASH[1], "P175": r[COST][DFLASH][1] >= THRESHOLD,
                "P177": BLOCK[0] <= x["dflash_tokens_per_target_call"]["gsm8k"] <= BLOCK[1]}
    out = {"P147": lowest(r, (COST,)) > FLOOR, "P148": abs(r[COST][OLD][0] - EARLIER["llama"]) <= DRIFT, "P149": x["store_for_suffix_decoding"][1] > 1,
           "P150": min((b for b in r[COST] if b in PUBLIC), key=lambda b: r[COST][b][0]) == RECYCLING, "P151": clean,
           "P159": lowest(r, (OURS, PLUS)) > FLOOR, "P160": close(r[OURS][TUNED]), "P161": close(r[COST][TUNED_COST]),
           "P162": PLUS_SPEED[0] <= r[PLUS_COST][TUNED_COST][0] <= PLUS_SPEED[1], "P163": RULE_LLAMA[0] <= r[COST][OURS][0] <= RULE_LLAMA[1], "P164": shared(x)}
    if "eagle3" in x:
        out["P145"] = x["eagle3"]["method"]["ratio"][1] > EAGLE_FLOOR
    return out


def score(sessions):
    out = dict(settings={}, verdicts={})
    for s, (rows, eagle) in sessions.items():
        x = out["settings"][s] = summary(rows, s)
        if eagle:
            x["eagle3"] = eagle_summary(eagle)
        if len(rows) == FULL[s]:
            out["verdicts"] |= {k: bool(v) for k, v in sorted(verdicts(s, x).items())}
        if s == "holdout6" and len(rows) == FULL[s]:
            low = lowest({o: d["all"] for o, d in x["ratios"].items()}, (OURS, PLUS))
            out["script_threshold"] = dict(lowest_bound_against_public=low, passed=bool(low > 1))
        if s.endswith("_gb10"):
            low = lowest({o: d["all"] for o, d in x["ratios"].items()}, (COST,))
            x["submission_threshold"] = dict(strongest=x["strongest"], lowest_bound_against_public=low, passed=bool(low >= THRESHOLD), complete=len(rows) == FULL[s])
    both = [s for s in ("holdout_gb10", "llama_gb10") if s in sessions and len(sessions[s][0]) == FULL[s]]
    if len(both) == 2:
        out["verdicts"]["P176"] = not any(out["settings"][s]["output_differences"]["above"] for s in both)
    above = [d for x in out["settings"].values() for part in ("output_differences", "draft_differences") for d in x[part]["above"]]
    failed = [k for k, v in out["verdicts"].items() if not v]
    out["next"] = ("Có chỗ lệch với chênh logit > 0,125: kiểm code trước khi dùng số liệu." if above else
                   "Không đạt: " + ", ".join(failed) + "." if failed else "Mọi dự đoán đều đứng." if out["verdicts"] else "Phiên chưa đủ câu, chưa chấm dự đoán.")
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
        lines += ["", f"Baseline công khai mạnh nhất: {NAMES[x['strongest']]}."
                  + (f" Cùng kho làm SuffixDecoding nhanh hơn {ci(x['store_for_suffix_decoding'])} lần." if "store_for_suffix_decoding" in x else "")]
        if "same_drafts" in x:
            d = x["same_drafts"]
            lines += ["", "Bản nháp giống `fixed64` ở các vòng bắt đầu sau cùng văn bản: " + "; ".join(f"{NAMES[a]} {v['same']}/{v['rounds']}" for a, v in d["per_arm"].items())
                  + f". Số câu cả năm cấu hình có bản nháp giống hệt: {d['prompts_with_equal_drafts']}/{x['prompts']}."]
        if "dflash_tokens_per_target_call" in x:
            lines += ["", "DFlash, số token mỗi lượt target: " + "; ".join(f"{g} {v}" for g, v in x["dflash_tokens_per_target_call"].items()) + "."]
        if "submission_threshold" in x:
            t = x["submission_threshold"]
            lines += ["", f"Ngưỡng 28/12 (cận dưới so với phương pháp công khai mạnh nhất ≥ 1,05): {'đạt' if t['passed'] else 'không đạt'}, cận dưới {t['lowest_bound_against_public']}"
                      + ("." if t["complete"] else ", tạm tính vì chưa đủ câu.")]
        lines += ["", f"Lệch output so với target: {x['output_differences']['differences']} chỗ, chênh logit lớn nhất {x['output_differences']['largest']}. "
                  f"Lệch bản nháp: chênh logit lớn nhất {x['draft_differences']['largest']}.", ""]
        if "eagle3" in x:
            e = x["eagle3"]
            lines += [f"**EAGLE-3** (cây {e['tree']}, {e['prompts']} câu không dùng để chọn cây): {ci(e['over_its_target'], 2)} lần so với target của nó. "
                      f"Mức tăng tốc của MimirDraft 64 (luật dừng cũ) gấp {ci(e['method']['ratio'])} lần mức của EAGLE-3.", ""]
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
