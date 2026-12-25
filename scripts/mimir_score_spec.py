"""Score the second half of Spec-Bench (MimirDraft session 4) alone and pooled with the first half (session 3): all 480 questions.
usage: mimir_score_spec.py RESULTS (zip or folder) --out DIR

Ratios, intervals and bootstrap unit (a question) as in mimir_score3.py; draws are stratified by group.
The halves are two streams: in each, every arm started from the math store alone. They ran in two Kaggle sessions, but every ratio
compares arms that ran on the same question in the same session.
Unfinished: the finished requests are scored, nothing is pooled and no verdict is given."""

import argparse
import json
from pathlib import Path

from mimir_score import export, load
from mimir_score3 import BASES, RECYCLING, section, summary, verdicts

ROOT = Path(__file__).resolve().parents[1]
FIRST = ROOT/"experiments/mimir_session3/mimir_session3.zip"
FULL = 280


def score(first, new):
    out = dict(prompts=dict(first=len(first), new=len(new)), new=summary(new, "spec"))
    above, verdict = out["new"]["output_differences"]["above"], {}
    if len(new) == FULL:
        assert len(first) == FULL and not {r["id"] for r in first} & {r["id"] for r in new}
        out["first"], out["all480"] = summary(first, "spec"), summary(first + new, "spec")
        r, old, both = (out[k]["ratios"] for k in ("new", "first", "all480"))
        verdict["P136"] = all(r["all"][b][1] > 1 for b in (RECYCLING, "fixed32", "fixed64"))
        verdict["P137"] = r["all"]["bucket64_drafts"][1] > 1
        verdict["P138"] = abs(r["all"]["fixed32"][0] - old["all"]["fixed32"][0]) <= .015
        verdict["P139"] = all(v["fixed64"][2] >= 1 for g, v in both.items() if g != "all")
    if verdict or above:
        verdict["P140"] = not above
    out["verdicts"] = {k: bool(v) for k, v in sorted(verdict.items())}
    out["next"] = ("Có chỗ lệch với chênh logit > 0,125: kiểm code trước khi dùng số liệu." if above else "Chưa đủ câu, chưa chấm dự đoán." if not verdict else
                   "Mọi dự đoán đều đứng." if all(verdict.values()) else "Hỏng: " + ", ".join(k for k, v in out["verdicts"].items() if not v) + ".")
    return out


def markdown(s):
    lines = ["# MimirDraft, phiên 4: nửa còn lại của Spec-Bench", "", f"Số yêu cầu: {s['prompts']['new']}/{FULL}. {s['next']}", ""]
    if "all480" in s:
        lines += section("Cả 480 câu (phiên 3 và phiên 4)", s["all480"], BASES["spec"])
    return "\n".join(lines + section("240 câu mới (phiên 4)", s["new"], BASES["spec"]) + verdicts(s)) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    phases, _ = load(args.results, ("spec",))
    if not phases["spec"]:
        raise SystemExit("No finished request yet")
    args.out.mkdir(parents=True, exist_ok=True)
    result = score(load(FIRST, ("spec",))[0]["spec"], phases["spec"])
    (args.out/"scores.json").write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n")
    (args.out/"report.md").write_text(markdown(result))
    export(phases, args.out, {None: []})
    print(markdown(result))


if __name__ == "__main__":
    main()
