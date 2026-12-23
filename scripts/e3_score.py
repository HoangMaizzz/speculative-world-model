"""Score E3 (docs/MEMORY_E2E_PREDICTIONS.vi.md, P100-P105) from e3_results.zip.
usage: e3_score.py e3_results.zip [--out scores.json]

Ratios are of ms per token (total wall time over total output tokens, prefill included). Intervals: bootstrap over prompts,
paired across arms, 10,000 draws; 97.5% for the two primary predictions (two workloads each), 95% elsewhere."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

ARMS = ("AR", "00", "10", "01", "11", "S01", "S11", "M")


def table(rows):
    """prompts x arms x (ms, tokens, Q packets, P calls, skipped rounds, tokens from skipped rounds, extra P tokens)."""
    def line(run):
        c = run["counts"]
        return (c["wall_ms"], len(run["tokens"]), c.get("draft_forwards", 0), c["rounds"], c.get("skipped_rounds", 0),
                c.get("skipped_tokens", 0), c.get("p_branch_extra_committed", 0))
    return np.array([[line(r["runs"][a]) for a in ARMS] for r in rows], float)


def score_workload(rows, seed=20261223, draws=10_000):
    data = table(rows)
    n = len(data)
    weights = np.random.default_rng(seed).multinomial(n, [1/n]*n, draws)
    total, boot = data.sum(0), np.tensordot(weights, data, 1)
    at = {a: i for i, a in enumerate(ARMS)}

    def cost(x, arm):
        return x[..., at[arm], 0] / x[..., at[arm], 1]

    def interval(fn, level=95.):
        tail = (100 - level) / 2
        low, high = np.percentile(fn(boot), [tail, 100-tail])
        return [round(float(v), 4) for v in (fn(total), low, high)]

    def speed(slow, fast, level=95.):
        return interval(lambda x: cost(x, slow) / cost(x, fast), level)
    out = dict(prompts=n, ms_per_token={a: round(float(cost(total, a)), 2) for a in ARMS},
               q_packets_per_100={a: round(float(100*total[at[a], 2]/total[at[a], 1]), 1) for a in ARMS},
               p_calls_per_100={a: round(float(100*total[at[a], 3]/total[at[a], 1]), 1) for a in ARMS},
               skipped_share_of_tokens={a: round(float(total[at[a], 5]/total[at[a], 1]), 3) for a in ("S01", "S11")},
               p_side_tokens_share={a: round(float(total[at[a], 6]/total[at[a], 1]), 3) for a in ("00", "10", "01", "11")})
    out["ratios"] = {"01/11 (97.5%)": speed("01", "11", 97.5), "S01/S11 (97.5%)": speed("S01", "S11", 97.5),
                     "00/10": speed("00", "10"), "00/01": speed("00", "01"), "10/11": speed("10", "11"),
                     "01/10": speed("01", "10"), "01/S01": speed("01", "S01"), "11/S11": speed("11", "S11"),
                     "S01/11": speed("S01", "11"), "S01/M": speed("S01", "M"), "AR/M": speed("AR", "M"),
                     "AR/S01": speed("AR", "S01"), "AR/S11": speed("AR", "S11"),
                     "retained share of the Q-side gain": interval(
                         lambda x: (cost(x, "01")/cost(x, "11") - 1) / (cost(x, "00")/cost(x, "10") - 1))}
    out["differs_from_AR"] = {a: sum(a in r["differs"] for r in rows) for a in ARMS[1:]}
    gaps = [abs(d["reference_minus_other"]) for r in rows for d in r["differs"].values() if "reference_minus_other" in d]
    out["largest_logit_gap_at_first_difference"] = max(gaps, default=0.)
    out["differences_without_a_gap"] = sum("reference_minus_other" not in d for r in rows for d in r["differs"].values())
    return out


def verdicts(w):
    """{prediction: holds}, each needing both workloads unless the ledger says otherwise."""
    r = {name: s["ratios"] for name, s in w.items()}
    both = lambda test: all(test(name) for name in ("math", "sum"))  # noqa: E731
    return dict(
        P100=both(lambda n: r[n]["01/11 (97.5%)"][0] >= 1.03 and r[n]["01/11 (97.5%)"][1] > 1),
        P101=both(lambda n: r[n]["01/11 (97.5%)"][0] - 1 >= .5 * (r[n]["00/10"][0] - 1)),
        P102=both(lambda n: r[n]["01/10"][1] > 1),
        P103=both(lambda n: r[n]["S01/S11 (97.5%)"][0] >= 1.03 and r[n]["S01/S11 (97.5%)"][1] > 1),
        P104=both(lambda n: r[n]["S01/M"][0] > 1) and r["math"]["S01/M"][1] > 1,
        P105=both(lambda n: max(w[n]["differs_from_AR"].values()) <= .25 * w[n]["prompts"]
                  and w[n]["largest_logit_gap_at_first_difference"] <= .125))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    with ZipFile(args.results) as z:
        names = z.namelist()
        manifest = json.loads(z.read("manifest.json"))
        rows = {w: [json.loads(z.read(n)) for n in sorted(names) if n.startswith(f"{w}_eval/")] for w in ("math", "sum")}
        choice = {w: json.loads(z.read(f"{w}_choice.json")) for w in rows if f"{w}_choice.json" in names}
    result = dict(revision=manifest["revision"], choice=choice, workloads={w: score_workload(r) for w, r in rows.items() if r})
    complete = all(len(rows[w]) == len(manifest["prompts"][w]["eval"]) for w in rows)
    result["complete"] = complete
    if complete:
        result["predictions"] = verdicts(result["workloads"])
    text = json.dumps(result, indent=1, ensure_ascii=False)
    print(text)
    if args.out:
        args.out.write_text(text + "\n")


if __name__ == "__main__":
    main()
