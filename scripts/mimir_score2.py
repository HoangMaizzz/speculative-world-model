"""Score MimirDraft session 2 and write the files to hand over.  usage: mimir_score2.py RESULTS (zip or folder) --out DIR

Ratios, intervals and files as in mimir_score.py. Test 3 is scored on prompts 51-200, after the frozen arm stopped learning.
Writes scores.json, report.md, per_prompt.csv and calls.jsonl. Unfinished tests are scored on their finished prompts and
get no verdict."""

import argparse
import json
from pathlib import Path

import numpy as np

from mimir_score import PAIRS, TARGET, column, draws, export, interval, largest_gap, load, table

NAMES = ("code", "llama", "switch")
FULL, BLOCK = 200, 50
FROZEN, CONTINUAL = "mimir64_frozen50", "mimir64_continual"
SWITCH_PAIRS = ((CONTINUAL, FROZEN), (CONTINUAL, "fixed64"), (FROZEN, "fixed64"))
BASELINES = ("fixed64_store.25", "fixed64_store.1", "bucket64_drafts")


def ratios(rows, pairs, use=None):
    """{pair: time per token of the second arm over the first's}, {pair: % fewer drafter calls per token}; `use`: prompt mask"""
    w, keep = draws(rows), np.ones(len(rows)) if use is None else use.astype(float)
    x = {a: [column(rows, a, f) for f in ("wall_ms", "draft_forwards", "tokens")] for a in rows[0]["runs"]}

    def rate(v, arm, k):
        return (v * keep @ x[arm][k]) / (v * keep @ x[arm][2])
    return ({f"{a} vs {b}": interval(lambda v: rate(v, b, 0) / rate(v, a, 0), w) for a, b in pairs},
            {f"{a} vs {b}": interval(lambda v: 100 * (1 - rate(v, a, 1) / rate(v, b, 1)), w) for a, b in pairs if b != TARGET})


def math_targets():
    from mimir_session2 import workload
    return workload()[2]


def score(phases, targets=None):
    """targets: outputs of the target on the math prompts of test 3 (session 1); read from the repository when missing"""
    out, verdict, above = dict(prompts={k: len(v) for k, v in phases.items()}), {}, []
    known = dict(targets if targets is not None else math_targets()) if phases["switch"] else {}
    known |= {r["id"]: list(r["runs"][TARGET]["tokens"]) for r in phases["code"]}
    for name in ("code", "llama"):
        rows = phases[name]
        if not rows:
            continue
        speed, calls = ratios(rows, PAIRS)
        gold = {r["id"]: list(r["runs"][TARGET]["tokens"]) for r in rows}
        out[name] = dict(table=table(rows, gold), ratios=speed, drafter_calls_saved_pct=calls, output_differences=largest_gap(rows, "outputs"))
        above += out[name]["output_differences"]["above"]
        if len(rows) == FULL:
            low = {b: speed[f"mimir64 vs {b}"][1] for b in ("fixed32", "fixed64", "mimir64_devfrozen", *BASELINES)}
            ids = dict(code=("P117", "P118", "P121"), llama=("P119", "P120", "P122"))[name]
            verdict |= dict(zip(ids, (low["fixed32"] > 1.02, low["fixed64"] > 1, min(low[b] for b in BASELINES) > 1)))
            if name == "code":
                verdict["P123"] = low["mimir64_devfrozen"] > 1
    rows = phases["switch"]
    if rows:
        at = np.arange(len(rows))
        blocks = {a: [round(float(100 * column(rows, a, "draft_forwards")[at // BLOCK == b].sum() / column(rows, a, "tokens")[at // BLOCK == b].sum()), 2)
                      for b in range((len(rows) - 1) // BLOCK + 1)] for a in rows[0]["runs"]}
        out["switch"] = dict(table=table(rows, known), calls_per_100_by_block=blocks, output_differences=largest_gap(rows, "outputs"),
                             draft_differences=largest_gap(rows, "drafts"), same_drafts_in_all_arms=sum(not r["drafts"] for r in rows))
        above += out["switch"]["output_differences"]["above"] + out["switch"]["draft_differences"]["above"]
        if len(rows) > BLOCK:
            out["switch"]["ratios"], out["switch"]["drafter_calls_saved_pct"] = ratios(rows, SWITCH_PAIRS, at >= BLOCK)
        if len(rows) == FULL:
            pair = f"{CONTINUAL} vs {FROZEN}"
            verdict["P111"], verdict["P125"] = out["switch"]["drafter_calls_saved_pct"][pair][1] > 0, out["switch"]["ratios"][pair][1] > 1
    if all(len(phases[n]) == FULL for n in NAMES) or above:
        verdict["P124"] = not above
    out["verdicts"] = {k: bool(v) for k, v in sorted(verdict.items())}
    out["next"] = ("Có chỗ lệch với chênh logit > 0,125: kiểm code trước khi dùng số liệu." if above else
                   "Mọi dự đoán đã chấm đều đứng." if verdict and all(verdict.values()) else
                   "Hỏng: " + ", ".join(k for k, v in out["verdicts"].items() if not v) + "." if verdict else "Chưa test nào đủ 200 câu.")
    return out, known


def markdown(s):
    ci = lambda v, d=3: f"{v[0]:.{d}f} [{v[1]:.{d}f}; {v[2]:.{d}f}]".replace(".", ",")  # noqa: E731
    n = s["prompts"]
    lines = ["# MimirDraft, phiên 2", "", f"Số câu: {n['code']} (code), {n['llama']} (Llama), {n['switch']} (đổi miền). {s['next']}", ""]
    for name, title in (("code", "Test 1, Qwen code"), ("llama", "Test 1, Llama toán"), ("switch", "Test 3: đổi miền")):
        if name not in s:
            continue
        x = s[name]
        lines += [f"## {title}", "", "| Cấu hình | token/giây | lượt drafter /100 | lượt target /100 | tỉ trọng drafter | dựng cây, ms/lượt | học, ms/lượt | khớp target |",
                  "|---|---|---|---|---|---|---|---|"]
        lines += [f"| {a} | {t['tokens_per_second']} | {t['drafter_calls_per_100']} | {t['target_calls_per_100']} | {t['drafter_time_share']} | "
                  f"{t['build_ms_per_call']} | {t['learn_ms_per_call']} | {t['same_output_as_target']} |" for a, t in x["table"].items()] + [""]
        if name == "switch":
            lines += ["| Lượt drafter /100, từng khối 50 câu | toán | code | toán | code |", "|---|---|---|---|---|"]
            lines += [f"| {a} | " + " | ".join(map(str, v + [""] * (4 - len(v)))) + " |" for a, v in x["calls_per_100_by_block"].items()] + [""]
        if "ratios" in x:
            lines += [f"| Cặp{', câu 51–200' if name == 'switch' else ''} | Nhanh hơn (lần), CI 95% | Lượt drafter bớt (%) |", "|---|---|---|"]
            lines += [f"| {k} | {ci(v)} | {ci(x['drafter_calls_saved_pct'][k], 1) if k in x['drafter_calls_saved_pct'] else '–'} |" for k, v in x["ratios"].items()] + [""]
        for part, label in (("output_differences", "output so với target"), ("draft_differences", "bản nháp giữa các cấu hình")):
            if part in x:
                lines += [f"Lệch {label}: {x[part]['differences']} chỗ, chênh logit lớn nhất {x[part]['largest']}.", ""]
    lines += ["| Dự đoán | Kết quả |", "|---|---|"] + [f"| {k} | {'đứng' if v else 'hỏng'} |" for k, v in s["verdicts"].items()]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    phases, _ = load(args.results, NAMES)
    if not any(phases.values()):
        raise SystemExit("No finished prompt yet")
    args.out.mkdir(parents=True, exist_ok=True)
    result, targets = score(phases)
    (args.out/"scores.json").write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n")
    (args.out/"report.md").write_text(markdown(result))
    export(phases, args.out, targets or {None: []})
    print(markdown(result))


if __name__ == "__main__":
    main()
