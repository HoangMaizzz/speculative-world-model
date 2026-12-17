"""Cost model for the speedup gap between the method and EAGLE-3 (P55-P57).

Each side's time per token is written in units of one autoregressive target step of its own framework:

    method:  t_m = q * a + p * (1 + d_m) + o_m
    EAGLE-3: t_E = r * (b + 1 + d_E) + o_E

q   drafter (Q) forwards per token          a    ms per Q forward / ms per AR step
p   target verify passes per token          d_m  extra cost of one verify pass (about 97 nodes) over an AR step
r   EAGLE-3 rounds per token                b    ms of head work per round (depth + 1 forwards) / ms per AR step
o   everything else per token (prefill, bookkeeping) / ms per AR step

Speedup over the target is 1 / t; the gap is R = t_E / t_m. Counts (q, p, r) do not depend on hardware at greedy
decoding; cost ratios (a, b, d, o) do. On GB10 they are read from a microbenchmark and plugged in (P56); before that,
a prior range comes from scaling the T4 ratios (P57).

T4 values: Kaggle T4x2, FP16, greedy, 200 Main prompts, commit 3ec2b88 (eagle_ref suite and eagle3 run of 17/12/2026).
"""
from __future__ import annotations

import argparse
import itertools
import json
from dataclasses import asdict, dataclass, replace


@dataclass(frozen=True)
class Costs:
    q: float   # Q forwards per token (fixed2_stop+mem_all)
    p: float   # verify passes per token
    a: float   # Q forward / AR step
    d_m: float  # verify pass / AR step - 1
    o_m: float  # other method time per token / AR step
    r: float   # EAGLE-3 rounds per token
    b: float   # head ms per round / AR step
    d_E: float  # EAGLE-3 verify pass / AR step - 1
    o_E: float  # other EAGLE-3 time per token / AR step


# Calibrated on T4 (ms per AR step: 66.12 in the method's framework, 68.27 in EAGLE's).
T4 = Costs(q=0.4000, p=0.1195, a=0.3571, d_m=0.2719, o_m=0.0113,
           r=0.1881, b=0.5562, d_E=0.4221, o_E=0.0146)
T4_MEASURED = {"method": 3.292, "eagle3": 2.586, "ratio": 1.273}


def predict(c: Costs) -> dict:
    t_m = c.q * c.a + c.p * (1 + c.d_m) + c.o_m
    t_E = c.r * (c.b + 1 + c.d_E) + c.o_E
    return {"method": 1 / t_m, "eagle3": 1 / t_E, "ratio": t_E / t_m}


def scaled(c: Costs, verify: float = 1.0, drafter: float = 1.0, head: float | None = None) -> Costs:
    """T4 ratios scaled for another device: `verify` scales d_m and d_E, `drafter` scales a and o, `head` scales b."""
    head = drafter if head is None else head
    return replace(c, a=c.a * drafter, b=c.b * head, d_m=c.d_m * verify, d_E=c.d_E * verify,
                   o_m=c.o_m * (drafter + head) / 2, o_E=c.o_E * (drafter + head) / 2)


def from_microbench(c: Costs, ms_ar_m: float, ms_q: float, ms_verify_m: float,
                    ms_ar_E: float, ms_head_round: float, ms_verify_E: float) -> Costs:
    """Replace the cost ratios with microbenchmark timings (ms); counts and overhead shares stay from T4."""
    return replace(c, a=ms_q / ms_ar_m, d_m=ms_verify_m / ms_ar_m - 1,
                   b=ms_head_round / ms_ar_E, d_E=ms_verify_E / ms_ar_E - 1)


# Prior for GB10 (P57). Measured compute/bandwidth balance is about 4x T4's (about 100 TFLOPS BF16 against about
# 205 GB/s), so the extra cost of a wide verify pass should shrink: 0.2-0.8 of T4's. Drafter and head forwards are
# bandwidth plus launch overhead while the 8B AR step gets slower (lower bandwidth): 0.5-1.1 of T4's ratio, with
# head and Q drafter allowed to differ by up to 0.15.
VERIFY_GRID = [round(0.20 + 0.05 * i, 2) for i in range(13)]
DRAFTER_GRID = [round(0.50 + 0.05 * i, 2) for i in range(13)]


def prior_grid(c: Costs = T4) -> list[dict]:
    out = []
    for v, fa, fb in itertools.product(VERIFY_GRID, DRAFTER_GRID, DRAFTER_GRID):
        if abs(fa - fb) > 0.151:
            continue
        out.append({"verify": v, "drafter": fa, "head": fb, **predict(scaled(c, v, fa, fb))})
    return out


def quantile(values: list[float], q: float) -> float:
    s = sorted(values)
    pos = q * (len(s) - 1)
    lo, hi = int(pos), min(int(pos) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def summary() -> dict:
    grid = prior_grid()
    ratios = [g["ratio"] for g in grid]
    return {
        "t4_model": predict(T4), "t4_measured": T4_MEASURED,
        "bound_verify_and_drafters_free": T4.r / T4.p,
        "central_gb10": predict(scaled(T4, verify=0.45, drafter=0.85)),
        "prior_points": len(grid),
        "prior_ratio": {"min": min(ratios), "q05": quantile(ratios, .05), "q50": quantile(ratios, .5),
                        "q95": quantile(ratios, .95), "max": max(ratios)},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--microbench", help="JSON with ms_ar_m, ms_q, ms_verify_m, ms_ar_E, ms_head_round, ms_verify_E")
    args = ap.parse_args()
    if args.microbench:
        with open(args.microbench) as f:
            costs = from_microbench(T4, **json.load(f))
        print(json.dumps({"costs": asdict(costs), "prediction": predict(costs)}, indent=2))
    else:
        print(json.dumps(summary(), indent=2))


if __name__ == "__main__":
    main()
