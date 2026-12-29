"""Selection on the drafts of session 9, CPU only.  usage: PYTHONPATH=scripts:src python replay.py   (writes replay.json beside this file)

Drafts: those that the tuned fixed policy wrote on the 300 holdout prompts in session 9 (stop rule on single tokens). They end inside a call
more often than under the reference rule, so the numbers check the code and give the size of the effects; they are not a forecast of speed.
expected   calls averaged over the draw, sum_t <p_t, V_t>; the bound must hold for it on every sequence. drawn: calls of the policies drawn."""
import json
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile
import ctypes as C

import numpy as np

import mimir_engine as M
import mimir_selection as L
import mimir_session5 as X

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def main():
    prompts, documents, eos, _ = X.workload("holdout")
    with ZipFile(ROOT/"experiments/mimir_session9/mimir_session9.zip") as z:
        rows = [json.loads(z.read(n)) for n in sorted(z.namelist()) if n.startswith("holdout6/")]
    logged = {k: sum(r["runs"][a]["counts"]["draft_forwards"] for r in rows) for k, a in
              dict(fixed="fixed64", bucket="bucket64_drafts", tuned="tuned64", mimir="mimir64", mimirx="mimirx64").items()}
    out = dict(rounds=0, session9_calls=logged)
    for name in ("select64", "select64_noise4"):
        s, ms, drawn, mean = L.Selection(M.SCENARIO9[name], eos, 151936, documents), [], 0, 0.
        begun = perf_counter()
        for (pid, _, prompt), row in zip(prompts, rows, strict=True):
            assert row["id"] == pid
            run = row["runs"]["tuned64"]
            s.start(prompt)
            for r in run["rounds"]:
                class Rule: engine = None
                horizon = min(16, 256 - r["offset"])
                s.draw(horizon, Rule)
                calls = (C.c_int * s.K)(*[-1] * s.K)
                ms.append(s.lib.ms_replay(s.h, M.ints(r["draft"]), len(r["draft"]), horizon, calls, (C.c_int * s.K)()))
                V = list(calls)
                drawn, mean = drawn + V[s.k], mean + float(np.dot(s.p, V))
                s.settle(V)
                s.observe(r["draft"], r["main_accepted"], r["emitted"])
            s.finish(run["tokens"])
        best = min(s.totals)
        out["rounds"] = s.round
        out[name] = dict(calls=dict(zip(s.names, s.totals)), best=s.names[s.totals.index(best)], drawn=drawn, expected=round(mean, 1),
                         above_best_pct=dict(drawn=round(100 * (drawn / best - 1), 3), expected=round(100 * (mean / best - 1), 3)),
                         bound=round(L.bound(s.K, s.spread), 1), bound_pct=round(100 * L.bound(s.K, s.spread) / best, 3), last_p=[round(x, 3) for x in s.p],
                         replay_ms=dict(mean=round(float(np.mean(ms)), 3), p99=round(float(np.percentile(ms, 99)), 3), max=round(max(ms), 3)))
        print(name, json.dumps(out[name]), round(perf_counter() - begun), "s", flush=True)
    a, b = out["select64"], out["select64_noise4"]
    out["useless_sources_add_pct"] = dict(selection=round(100 * (b["expected"] / a["expected"] - 1), 2), **{k: round(100 * (b["calls"][k + "+"] / a["calls"][k] - 1), 2) for k in L.KINDS})
    (HERE/"replay.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out["useless_sources_add_pct"]), out["session9_calls"])


if __name__ == "__main__":
    main()
