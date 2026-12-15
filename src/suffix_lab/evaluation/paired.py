"""Paired speed ratios with dataset-stratified resampling."""
import numpy as np


def paired(rows, base, method):
    if not rows:
        return None
    totals = np.zeros(2)
    draws = np.zeros((2000,2))
    rng = np.random.default_rng(925)
    for domain in sorted({r["dataset"] for r in rows}):
        times = np.array([[r["runs"][a]["counts"]["wall_ms"] for a in (base,method)]
                          for r in rows if r["dataset"] == domain])
        totals += times.sum(axis=0)
        draws += times[rng.integers(len(times),size=(len(draws),len(times)))].sum(axis=1)
    return dict(n=len(rows), wall_ratio=totals[0]/totals[1],
                ci95=np.quantile(draws[:,0]/draws[:,1],[.025,.975]).tolist())
