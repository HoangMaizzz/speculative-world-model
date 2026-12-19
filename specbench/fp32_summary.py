"""Summary of the FP32 recompute of the Spec-Bench first divergences (P86). Input: the JSON lines written by
scripts/divergence_fp32.py for experiments/specbench/fp32_cases.json."""
import argparse
import json
from pathlib import Path

import numpy as np


def summarize(cases, rows):
    by_key = {(c["prompt"], c["k"], c["target_token"], c["arm_token"]): c for c in cases}

    def block(rs):
        if not rs:
            return dict(n=0)
        gap = np.array([r["fp32_gap_target_minus_arm"] for r in rs])
        pair = [r["fp32_argmax_is"] in ("target", "arm") and abs(abs(r["fp32_gap_target_minus_arm"]) - r["fp32_top1_minus_top2"]) < 1e-4
                for r in rs]
        return dict(n=len(rs), argmax_target=sum(r["fp32_argmax_is"] == "target" for r in rs),
                    argmax_arm=sum(r["fp32_argmax_is"] == "arm" for r in rs),
                    argmax_other=sum(r["fp32_argmax_is"] == "other" for r in rs),
                    top2_is_the_pair=int(sum(pair)), abs_gap_median=float(np.median(np.abs(gap))),
                    abs_gap_max=float(np.abs(gap).max()), abs_gap_le_0_06=int((np.abs(gap) <= 0.06).sum()))

    matched = [(r, by_key[(r["prompt"], r["k"], r["target_token"], r["arm_token"])]) for r in rows]
    return dict(all=block([r for r, _ in matched]), a11=block([r for r, c in matched if "A11" in c["seen_in"]]),
                cases_expected=len(cases), cases_scored=len(matched))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cases", type=Path, required=True)
    ap.add_argument("--rows", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    res = summarize(json.loads(a.cases.read_text()), [json.loads(l) for l in a.rows.open() if l.strip()])
    a.out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
