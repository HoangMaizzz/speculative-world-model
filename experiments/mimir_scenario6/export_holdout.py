"""Token file for recall_replay from the 300 holdout prompts of GPU session 3, which chose no parameter of any policy.
usage: PYTHONPATH=scripts:src:experiments/recall_2026_12_24 python export_holdout.py OUT_DIR

The drafts are those of `fixed32`, cut by its stop rule: every policy is replayed on the same drafts, and counts are conditional on
where that rule cut them."""
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import export_logs
import mimir_session3

ROOT = Path(__file__).resolve().parents[2]


def main():
    export_logs.OUT = Path(sys.argv[1])
    prompts, stores, eos, _, _ = mimir_session3.workload()
    with ZipFile(ROOT/"experiments/mimir_session3/mimir_session3.zip") as z:
        rows = [json.loads(z.read(f"holdout/{i:03}.json")) for i in range(len(prompts))]
    data = []
    for (pid, group, tokens), row in zip(prompts, rows, strict=True):
        assert row["id"] == pid
        run = row["runs"]["fixed32"]
        data.append(dict(id=pid, group=group, pre=tokens, y=run["tokens"], rounds=run["rounds"]))
    export_logs.write("holdout", eos, [([], stores["holdout"])], data, fixed=False)


if __name__ == "__main__":
    main()
