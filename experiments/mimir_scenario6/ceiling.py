"""How much could a better ranking of the memory save?  usage: as analyze.py, in the same WORK_DIR after analyze.py.  Writes ceiling.json.

perfect  a drafter call goes on for as long as the next greedy token is proposed by any memory source at that place, whatever the width:
         the fewest calls that any ranking of these candidates could reach on these drafts.
widths   the tuned fixed policy, MimirDraft and MimirDraft with the fixed score at 32 to 256 nodes.
speed    1 / (1 - share * fewer calls), share = drafter time over wall time of mimir64 in session 3; tree width is taken as free."""
import json
from pathlib import Path
import subprocess
import sys

import analyze as A

WALK = "for (auto& q : nd) if (q.len == len && !memcmp(q.tok, d.data() + i, len * sizeof(int))) { in = true; break; }"
PERFECT = ("{ static Mimir::Node N; Seq b(ctx); b.insert(b.end(), d.begin() + i, d.begin() + j); rec->node(b.data() + b.size(), min<size_t>(8, b.size()), en.src, N);"
           " for (int t : N.tok) in |= t == d[j]; (void)len; }")


def main():
    work = Path(sys.argv[1]).resolve()
    folder, source = work/"perfect", (work/"engine/replay.cpp").read_text()
    folder.mkdir(exist_ok=True)
    assert source.count(WALK) == 1
    (folder/"replay.cpp").write_text(source.replace(WALK, PERFECT))
    (folder/"mimir_tree.hpp").write_text((work/"engine/mimir_tree.hpp").read_text())
    subprocess.run(["g++", "-O3", "-march=native", "-std=c++17", str(folder/"replay.cpp"), "-o", str(folder/"replay")], check=True)
    gpu = [r["runs"]["mimir64"]["counts"] for r in A.members("experiments/mimir_session3/mimir_session3.zip", "holdout/")]
    share = sum(c["draft_ms"] for c in gpu) / sum(c["wall_ms"] for c in gpu)
    out = dict(drafter_share=round(share, 3), fewer_calls_pct_for_10pct_speed=round(100 * (1 - 1 / 1.1) / share, 1), sets={})
    for data in ("math", "code", "llama", "holdout"):
        def calls(policy, width, binary="engine"):
            return int(A.replay(work, binary, data, [f"policy={policy}", f"width={width}"])[0].sum())
        tuned = calls("tuned", 64)
        fewer = 1 - calls("recall", 64, "perfect") / tuned
        out["sets"][data] = dict(tuned64=tuned, perfect_fewer_calls_pct=round(100 * fewer, 1), perfect_speed=round(1 / (1 - share * fewer), 3),
                                 widths={w: {p: calls(q, w) for p, q in (("tuned", "tuned"), ("mimir", "recall"), ("mimirx", "mimirx"))} for w in (32, 64, 128, 256)})
        print(data, json.dumps(out["sets"][data]), flush=True)
    (A.HERE/"ceiling.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
