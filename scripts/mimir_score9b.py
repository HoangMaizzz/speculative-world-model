"""Score Kaggle session 13 (mimir_scenario9b.py).  usage: mimir_score9b.py RESULTS --out DIR

RESULTS: the zip or folder of the session. Speed ratio a/b = total ms per output token of b over that of a, everything included; 95% intervals:
paired bootstrap over prompts, stratified by dataset, 10,000 draws. Files written: those of mimir_score9.py.

Checks before any speed is read: the draw follows its formula and the calls averaged over it stay within the bound (all three selection arms);
output equal to the target's up to near ties."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))

from mimir_score import TARGET, export, interval, largest_gap, load, table
from mimir_score3 import Units, ci
from mimir_score5 import LABELS
from mimir_score9 import FULL, calls_rate, selection, write_rounds
from mimir_scenario9b import PHASE, SUFFIX

OURS, CAL80, DEDUP, NOMEM = "select64", "select64_cal80", "select64_dedup", "nomem_own"
TUNED, LEARNED, SCORED = "tuned64_cost", "mimir64_cost", "mimirx64_cost"
ORDER = (TARGET, NOMEM, SUFFIX, OURS, CAL80, DEDUP, TUNED, LEARNED, SCORED)
NAMES = LABELS | {NOMEM: "Cùng drafter, không bộ nhớ, chi phí riêng", OURS: "**MimirDraft (selection)**", CAL80: "Selection, chi phí đo trên 80 câu", DEDUP: "Selection, bỏ 7 văn bản trùng",
                  TUNED: "Cố định tinh chỉnh, luật chi phí cũ", LEARNED: "MimirDraft-L, luật chi phí cũ", SCORED: "MimirDraft-L + điểm cố định, luật chi phí cũ"}
PAIRS = ((OURS, TARGET), (OURS, SUFFIX), (OURS, NOMEM), (NOMEM, TARGET), (OURS, TUNED), (OURS, LEARNED), (OURS, SCORED), (CAL80, OURS), (DEDUP, OURS),
         (CAL80, TUNED), (LEARNED, TUNED), (SCORED, TUNED), (LEARNED, SUFFIX))
SELECT = (OURS, CAL80, DEDUP)
LIMITS = dict(P165=(.985, 1.015), P166=(1., 1.025), P167=(1.6, 1.69), P190=(1.2, 1.5), P191=(2., 2.6), P192=1., P193=(.955, 1.), P194=(.995, 1.025), P195=(1.56, 1.62), P196=(.99, 1.01), P197=1.)


def key(a, b):
    return f"{a} / {b}"


def summary(rows):
    units = Units(rows, PHASE)
    parts = {"all": None} | {g: [g] for g in dict.fromkeys(units.group)}
    pairs = {g: {key(a, b): units.pair(a, b, only) for a, b in PAIRS} for g, only in parts.items()}
    dedup = interval(lambda v: 100 * (calls_rate(units, DEDUP)(v) / calls_rate(units, OURS)(v) - 1), units.w)
    drafts = {a: round(sum(len(x["draft"]) for r in rows for x in r["runs"][a]["rounds"]) / sum(len(r["runs"][a]["rounds"]) for r in rows), 3) for a in ORDER if a not in (TARGET, SUFFIX)}
    return dict(prompts=len(rows), table=table(rows, {r["id"]: list(r["runs"][TARGET]["tokens"]) for r in rows}), ratios={g: {k: v[0] for k, v in x.items()} for g, x in pairs.items()},
                calls_saved_pct={k: v[1] for k, v in pairs["all"].items() if v[1]}, dedup_calls_pct=dedup, tokens_per_draft=drafts,
                selection={a: selection(rows, a) for a in SELECT}, output_differences=largest_gap(rows, "outputs"))


def verdicts(x):
    r, s = x["ratios"]["all"], x["selection"].values()

    def point(name, a, b):
        return LIMITS[name][0] <= r[key(a, b)][0] <= LIMITS[name][1]
    return {"P165": LIMITS["P165"][0] < r[key(LEARNED, TUNED)][1] and r[key(LEARNED, TUNED)][2] < LIMITS["P165"][1], "P166": point("P166", SCORED, TUNED),
            "P167": point("P167", LEARNED, SUFFIX), "P168": not x["output_differences"]["above"], "P190": point("P190", NOMEM, TARGET), "P191": point("P191", OURS, NOMEM),
            "P192": abs(x["dedup_calls_pct"][0]) <= LIMITS["P192"], "P193": point("P193", OURS, TUNED), "P194": point("P194", CAL80, OURS), "P195": point("P195", OURS, SUFFIX),
            "P196": point("P196", DEDUP, OURS), "P197": all(v["within_bound"] and v["above_best_pct"]["made"] <= LIMITS["P197"] for v in s)}


def score(rows):
    x = summary(rows)
    out = dict(result=x, verdicts={k: bool(v) for k, v in verdicts(x).items()} if len(rows) == FULL else {})
    failed = [k for k, v in out["verdicts"].items() if not v]
    broken = x["output_differences"]["above"] or any(v["probabilities_differ"] or not v["within_bound"] for v in x["selection"].values())
    out["next"] = ("Kiểm code trước khi dùng số liệu: có chỗ lệch không phải hòa điểm, hoặc phép rút không đúng công thức." if broken else
                   "Không đạt: " + ", ".join(failed) + "." if failed else "Mọi dự đoán đều đứng." if out["verdicts"] else "Phiên chưa đủ câu, chưa chấm dự đoán.")
    return out


def markdown(s, manifest):
    x = s["result"]
    lines = ["# Phiên 13: phần còn lại của kịch bản 9", "", s["next"], "", f"Qwen 1.5B → 7B, {x['prompts']}/{FULL} câu holdout, W = 64."]
    if "costs" in manifest:
        lines += ["", "| Hằng số đóng băng | ms mỗi lượt drafter | token mỗi giây | một lượt đáng giá (token) | số câu |", "|---|---|---|---|---|"]
        lines += [f"| {name} | {c['q_ms']:.2f} | {1000 * c['rate']:.2f} | {c['q_ms'] * c['rate']:.2f} | {c['prompts']} |" for name, c in manifest["costs"].items()]
    lines += ["", "| Cấu hình | token/giây | lượt drafter /100 | lượt target /100 | token mỗi bản nháp | tỉ trọng drafter | khớp target |", "|---|---|---|---|---|---|---|"]
    for a in ORDER:
        v, q = x["table"][a], x["table"][a]["drafter_calls_per_100"] > 0
        lines.append(f"| {NAMES[a]} | " + " | ".join(map(str, [v["tokens_per_second"], v["drafter_calls_per_100"] if q else "–", v["target_calls_per_100"], x["tokens_per_draft"].get(a, "–"),
                                                             v["drafter_time_share"] if q else "–", v["same_output_as_target"]])) + " |")
    groups = list(x["ratios"])
    lines += ["", "Tỉ số tốc độ, CI 95%:", "", "| A nhanh hơn B | " + " | ".join(groups) + " |", "|---" * (len(groups) + 1) + "|"]
    lines += [f"| {NAMES[a]} / {NAMES[b]} | " + " | ".join(ci(x["ratios"][g][key(a, b)]) for g in groups) + " |" for a, b in PAIRS]
    lines += ["", f"Bỏ 7 văn bản trùng: lượt drafter mỗi token đổi {ci(x['dedup_calls_pct'], 2)}%.", "", "| Selection | chính sách tốt nhất | hơn tốt nhất (%) | cận (%) | rút π0 | chờ phát lại (ms/vòng) |", "|---|---|---|---|---|---|"]
    lines += [f"| {NAMES[a]} | {v['best']} | {v['above_best_pct']['made']} | {v['bound_pct']} | {v['drawn_share']['tuned']} | {v['wait_ms']} |" for a, v in x["selection"].items()]
    lines += ["", f"Lệch output so với target: {x['output_differences']['differences']} chỗ, chênh logit lớn nhất {x['output_differences']['largest']}.", ""]
    if s["verdicts"]:
        lines += ["| Dự đoán | Kết quả |", "|---|---|"] + [f"| {k} | {'đứng' if v else 'hỏng'} |" for k, v in s["verdicts"].items()]
    return "\n".join(lines) + "\n"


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
    write_rounds(rows, args.out, SELECT, lambda a: "none" if a in (TARGET, NOMEM) else "store without 7 texts" if a == DEDUP else "store")
    print(markdown(result, manifest))


if __name__ == "__main__":
    main()
