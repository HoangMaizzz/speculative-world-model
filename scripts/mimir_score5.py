"""Score MimirDraft sessions 5-8, the final method against published baselines.  usage: mimir_score5.py RESULTS [RESULTS ...] --out DIR

RESULTS: the zip or folder of one session, or of several; a prediction gets a verdict only when both of its settings (holdout and
llama) are complete. Sessions 5 and 6 (math, code) get the same tables and checks but no verdict: they were replaced by the holdout.
Speed ratio = total ms per output token of the baseline over that of MimirDraft 64, everything included. 95% intervals: bootstrap over
prompts, paired, stratified by dataset, 10,000 draws. "Free drafting" counts only the target's time of a baseline (prefill and
verification): MimirDraft builds its trees in C++, so this shows what is left if a baseline proposed tokens at no cost at all.
EAGLE-3 runs with its own target code, so it is compared by speedup over the target in each code base (eagle3_tune.py), on the 160
prompts that did not choose its tree."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

from mimir_score import TARGET, column, export, interval, largest_gap, load, table
from mimir_score3 import Units, ci
from mimir_session5 import OLD, OURS, PUBLIC, REST_STORE, SESSION, SUFFIX, SUFFIX_STORE

RECYCLING = "token_recycling"
FREE = (RECYCLING, SUFFIX, SUFFIX_STORE, REST_STORE)
FULL = dict(math=200, code=200, llama=200, holdout=300)
MAIN = ("holdout", "llama")
CHECKS = ("P147", "P148", "P149", "P150", "P151")
FLOOR, EAGLE_FLOOR, DRIFT = 1.3, 1.15, .015
EARLIER = dict(math=1.080, code=1.092, llama=1.046, holdout=1.081)     # MimirDraft 64 over fixed32 in sessions 1 to 3
STRONGEST = dict(math=(RECYCLING,), code=(SUFFIX, SUFFIX_STORE), llama=(RECYCLING,), holdout=(SUFFIX_STORE,))
TITLES = dict(math="Qwen 1.5B → 7B, toán", code="Qwen 1.5B → 7B, code", llama="Llama 1B → 8B, toán", holdout="Qwen 1.5B → 7B, 300 câu holdout")
LABELS = {TARGET: "Target một mình", OLD: "Cố định 32 (method cũ)", OURS: "**MimirDraft 64**", "hf_pld": "HF prompt lookup", "hf_assisted": "HF assisted (cùng drafter)",
          RECYCLING: "Token Recycling", SUFFIX: "SuffixDecoding", SUFFIX_STORE: "SuffixDecoding + cùng kho", REST_STORE: "REST + cùng kho", "ouro4_hist": "Ouroboros"}


def read(source):
    """(setting, rows, manifest, EAGLE-3 summary or None)"""
    source = Path(source)
    if source.is_dir():
        eagle = [p.read_bytes() for p in source.glob("eagle/*/eagle_tune_results.json")]
    else:
        with ZipFile(source) as z:
            eagle = [z.read(n) for n in z.namelist() if n.startswith("eagle/") and n.endswith("/eagle_tune_results.json")]
    _, manifest = load(source, ())
    setting = manifest["setting"]
    eagle = json.loads(eagle[0]) if len(eagle) == 1 else None
    return setting, load(source, (setting,))[0][setting], manifest, eagle if eagle and eagle.get("finished") else None


def summary(rows, setting):
    units = Units(rows, setting)
    parts = {"all": None} | {g: [g] for g in dict.fromkeys(units.group)}
    if setting == "holdout":
        parts |= {"toán": ["math500", "gsm8k"], "code": ["humaneval", "mbpp"]}
    others = [a for a in (TARGET, OLD, *PUBLIC) if a in rows[0]["runs"]]

    def free(arm):
        w = units.w
        ours, tokens = units.total(OURS, "wall_ms"), units.total(OURS, "tokens")
        ms = units.total(arm, "prefill_ms") + units.total(arm, "verify_ms")
        return interval(lambda v: (v @ ms) / (v @ units.total(arm, "tokens")) / ((v @ ours) / (v @ tokens)), w)
    ratios = {part: {b: units.pair(OURS, b, g)[0] for b in others} for part, g in parts.items()}
    public = [a for a in others if a in PUBLIC]
    return dict(prompts=len(rows), table=table(rows, {r["id"]: list(r["runs"][TARGET]["tokens"]) for r in rows}), ratios=ratios,
                over_target={a: interval(lambda v, a=a: rate(units, TARGET)(v) / rate(units, a)(v), units.w) for a in (OURS, OLD, *public)},
                free_drafting={a: free(a) for a in FREE if a in public},
                store_for_suffix_decoding=interval(lambda v: rate(units, SUFFIX)(v) / rate(units, SUFFIX_STORE)(v), units.w),
                strongest=min(public, key=lambda a: ratios["all"][a][0]),
                calls_per_token={a: round(float(column(rows, a, "rounds").sum() / column(rows, a, "tokens").sum()), 4) for a in rows[0]["runs"]},
                output_differences=largest_gap(rows, "outputs"))


def rate(units, arm):
    ms, tokens = units.total(arm, "wall_ms"), units.total(arm, "tokens")
    return lambda v: (v @ ms) / (v @ tokens)


def eagle_summary(result):
    g = result["summary"]["groups"]["held_out_160"]
    return dict(tree=result["summary"]["best"], prompts=g["n"], tokens_per_second=g["eagle3_tuned_tokens_per_second"],
                over_its_target=g["eagle3_tuned_vs_naive"], default_over_its_target=g["eagle3_vs_naive"], method=g["method_over_eagle3_tuned"],
                method_over_default=g["method_over_eagle3"], same_output_as_its_target=g["tuned_matches_naive"])


def score(sessions):
    """sessions: {setting: (rows, eagle result or None)}"""
    out, checks, above = dict(settings={}), {}, []
    for s, (rows, eagle) in sessions.items():
        x = out["settings"][s] = summary(rows, s)
        above += x["output_differences"]["above"]
        if eagle:
            x["eagle3"] = eagle_summary(eagle)
        if len(rows) < FULL[s]:
            continue
        r = x["ratios"]["all"]
        checks[s] = dict(P147=all(r[a][1] > FLOOR for a in r if a in PUBLIC), P148=abs(r[OLD][0] - EARLIER[s]) <= DRIFT,
                         P149=x["store_for_suffix_decoding"][1] > 1, P150=x["strongest"] in STRONGEST[s], P151=not x["output_differences"]["above"])
    out["checks"] = {s: {k: bool(v) for k, v in c.items()} for s, c in checks.items()}
    verdict = {}
    if set(MAIN) <= set(checks):
        verdict = {k: all(checks[s][k] for s in MAIN) for k in CHECKS}
    if "llama" in checks and "eagle3" in out["settings"]["llama"]:
        verdict["P145"] = out["settings"]["llama"]["eagle3"]["method"]["ratio"][1] > EAGLE_FLOOR
    if above:
        verdict["P151"] = False
    out["verdicts"] = {k: bool(v) for k, v in sorted(verdict.items())}
    failed = [f"{k} ({s})" for s, c in checks.items() for k, v in c.items() if not v] + ["P145"] * (verdict.get("P145") is False)
    out["next"] = ("Có chỗ lệch với chênh logit > 0,125: kiểm code trước khi dùng số liệu." if above else
                   "Không đạt: " + ", ".join(failed) + "." if failed else
                   "Mọi mục đã chấm đều đạt." if checks else "Chưa thiết lập nào đủ câu.")
    return out


def markdown(s):
    lines = ["# MimirDraft 64 so với các baseline công khai", "", s["next"], "",
             "| Nhanh hơn target (lần), CI 95% | " + " | ".join(TITLES[k] for k in s["settings"]) + " |", "|---" * (len(s["settings"]) + 1) + "|"]
    for a in (OURS, OLD, *PUBLIC):
        cells = [ci(x["over_target"][a], 2) if a in x["over_target"] else "–" for x in s["settings"].values()]
        lines.append(f"| {LABELS[a]} | " + " | ".join(cells) + " |")
    lines.append("")
    for name, x in s["settings"].items():
        t = x["table"]
        lines += [f"## {TITLES[name]} ({x['prompts']}/{FULL[name]} câu)", "",
                  "| Cấu hình | token/giây | MimirDraft 64 nhanh hơn, CI 95% | nếu lập nháp không tốn gì | lượt target /100 token | lượt drafter /100 token | khớp target |", "|---" * 7 + "|"]
        for a in (TARGET, *(a for a in PUBLIC if a in t), OLD, OURS):
            free, v = x["free_drafting"].get(a), t[a]
            hf = a.startswith("hf_")        # generate() does not report its rounds
            lines.append(f"| {LABELS[a]} | {v['tokens_per_second']} | {'–' if a == OURS else ci(x['ratios']['all'][a])} | {ci(free) if free else '–'} | "
                         f"{'–' if hf else v['target_calls_per_100']} | {'–' if hf or not v['drafter_calls_per_100'] else v['drafter_calls_per_100']} | {v['same_output_as_target']} |")
        lines += ["", "| Nhóm | " + " | ".join(LABELS[a] for a in x["ratios"]["all"]) + " |", "|---" * (len(x["ratios"]["all"]) + 1) + "|"]
        lines += [f"| {g} | " + " | ".join(ci(v) for v in r.values()) + " |" for g, r in x["ratios"].items()]
        lines += ["", f"Cùng kho làm SuffixDecoding nhanh hơn {ci(x['store_for_suffix_decoding'])} lần. Baseline mạnh nhất: {LABELS[x['strongest']]}. "
                  f"Lệch output so với target: {x['output_differences']['differences']} chỗ, chênh logit lớn nhất {x['output_differences']['largest']}.", ""]
        if "eagle3" in x:
            e = x["eagle3"]
            lines += [f"**EAGLE-3** (cây {e['tree']}, {e['prompts']} câu không dùng để chọn cây): {e['tokens_per_second']:.1f} token/giây, {ci(e['over_its_target'], 2)} lần so với "
                      f"target của nó; cây mặc định {ci(e['default_over_its_target'], 2)}. Mức tăng tốc của MimirDraft 64 gấp {ci(e['method']['ratio'])} lần mức của EAGLE-3 "
                      f"({e['method']['method_speedup']:.2f} so với {e['method']['eagle_speedup']:.2f}).", ""]
    if s["checks"]:
        lines += ["| Mục | " + " | ".join(TITLES[k] for k in s["checks"]) + " |", "|---" * (len(s["checks"]) + 1) + "|"]
        lines += [f"| {k} | " + " | ".join("đạt" if c[k] else "không đạt" for c in s["checks"].values()) + " |" for k in CHECKS] + [""]
    if s["verdicts"]:
        lines += ["| Dự đoán | Kết quả |", "|---|---|"] + [f"| {k} | {'đứng' if v else 'hỏng'} |" for k, v in s["verdicts"].items()]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    found, commits = {}, set()
    for source in args.results:
        setting, rows, manifest, eagle = read(source)
        assert setting not in found, f"Two results for {setting}"
        commits.add(manifest["revision"])
        if rows:
            found[setting] = (rows, eagle)
    if not found:
        raise SystemExit("No finished prompt yet")
    if len(commits) > 1:
        print("Note: the sessions ran different commits")
    found = {s: found[s] for s in SESSION if s in found}
    args.out.mkdir(parents=True, exist_ok=True)
    result = score(found)
    (args.out/"scores.json").write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n")
    (args.out/"report.md").write_text(markdown(result))
    export({s: rows for s, (rows, _) in found.items()}, args.out, {None: []})
    print(markdown(result))


if __name__ == "__main__":
    main()
