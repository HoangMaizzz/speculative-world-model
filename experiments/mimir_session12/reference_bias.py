"""Does the policy whose calls decide where a draft ends get an advantage in the replay?  CPU only.
usage: PYTHONPATH=scripts:src python reference_bias.py   (writes reference_bias.json beside this file)

Session 12 has three arms that ended their drafts at the ends of their own calls: tuned64_fc, mimir64_fc and tuned64_fc_noise4. Every policy
is replayed on the drafts of each. The policy that ended the drafts never wastes part of its last call; the others do."""
import json
from pathlib import Path
from zipfile import ZipFile
import ctypes as C

import numpy as np

import mimir_engine as M
import mimir_selection as L
import mimir_session5 as X

HERE = Path(__file__).resolve().parent
ARMS = {"tuned64_fc": "select64", "mimir64_fc": "select64", "tuned64_fc_noise4": "select64_noise4"}


def main():
    prompts, documents, eos, _ = X.workload("holdout")
    with ZipFile(HERE/"mimir_session12.zip") as z:
        rows = {r["id"]: r for r in (json.loads(z.read(n)) for n in sorted(z.namelist()) if n.startswith("scenario9/"))}
    out = {}
    for arm, policies in ARMS.items():
        s, mean, per = L.Selection(M.SCENARIO9[policies], eos, 151936, documents), 0., []
        for pid, _, prompt in prompts:
            run, total = rows[pid]["runs"][arm], np.zeros(s.K, int)
            s.start(prompt)
            for r in run["rounds"]:
                calls = (C.c_int * s.K)(*[-1] * s.K)
                s.lib.ms_replay(s.h, M.ints(r["draft"]), len(r["draft"]), min(16, 256 - r["offset"]), calls, (C.c_int * s.K)())
                V = list(calls)
                mean, total = mean + float(np.dot(L.probabilities(s.totals, s.spread), V)), total + V
                s.settle(V)
                s.observe(r["draft"], r["main_accepted"], r["emitted"])
            s.finish(run["tokens"])
            per.append(total.tolist())
        out[arm] = dict(calls=dict(zip(s.names, s.totals)), made=sum(r["runs"][arm]["counts"]["draft_forwards"] for r in rows.values()),
                        expected_of_selection=round(mean, 1), last_p=dict(zip(s.names, (round(p, 4) for p in L.probabilities(s.totals, s.spread)))), per_prompt=per)
        print(arm, {k: v for k, v in out[arm].items() if k != "per_prompt"}, flush=True)
    (HERE/"reference_bias.json").write_text(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
