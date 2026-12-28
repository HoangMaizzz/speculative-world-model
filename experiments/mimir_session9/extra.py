"""What mimir_score6.py leaves out of session 9.  usage: PYTHONPATH=scripts:src python extra.py   (writes extra.json beside this file)

ratios    mimir64_cost, the stop rule of sessions 1-8, over every other arm: time per token, 95% bootstrap interval over prompts
bound     N <= R + sum L/b per prompt on the GPU's own drafts (see experiments/mimir_check_2026_12_27/check.py)
drafts    rounds whose draft differs from fixed64's after the same text: another token, or the same tokens cut elsewhere"""
from collections import Counter
import json
from math import log
from pathlib import Path
from zipfile import ZipFile

from mimir_score import load
from mimir_score3 import Units

HERE = Path(__file__).resolve().parent


def main():
    archive = HERE/"mimir_session9.zip"
    rows = load(archive, ("holdout6",))[0]["holdout6"]
    units, arms = Units(rows, "holdout6"), list(rows[0]["runs"])
    out = dict(ratios={a: units.pair("mimir64_cost", a)[0] for a in arms if a != "mimir64_cost"}, bound={}, drafts={})
    sums = {}
    with ZipFile(archive) as z:
        for c in map(json.loads, z.read("calls.jsonl").decode().splitlines()):
            s = sums.setdefault((c["arm"], c["prompt"]), [0, 0.])
            s[0] += 1
            b = log(c["width"] / c["mass"]) if c["nodes"] == c["width"] else log(1e4)
            s[1] += 1 if c["ends_draft"] else sum(min(x, b) for x in c["losses"]) / b
    for arm in ("mimir64", "mimirx64"):
        v = [s for (a, _), s in sums.items() if a == arm]
        out["bound"][arm] = dict(prompts=len(v), N=sum(n for n, _ in v), right_side=round(sum(r for _, r in v)), violations=sum(n > r + 1e-6 for n, r in v))
    for arm in ("tuned64", "bucket64_drafts", "mimir64", "mimirx64"):
        kinds = Counter()
        for r in rows:
            a, b = r["runs"]["fixed64"], r["runs"][arm]
            at = {x["offset"]: x["draft"] for x in b["rounds"]}
            for x in a["rounds"]:
                o = x["offset"]
                if o in at and a["tokens"][:o] == b["tokens"][:o]:
                    n = min(len(at[o]), len(x["draft"]))
                    kinds["same" if at[o] == x["draft"] else "another token" if at[o][:n] != x["draft"][:n] else "cut elsewhere"] += 1
        out["drafts"][arm] = dict(kinds)
    (HERE/"extra.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
