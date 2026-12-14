"""Counterfactual replay (from the fixed2_stop log) of the E2E arm fixed2_stop+mem_clusterK with the exact routing code
the GPU suite uses (memory_bank.ClusterBank), next to mem_all and mem_sim64. Usage:
  replay_cluster_bank.py <name> <run folder> [<memory_corpus.zip>]   (no bundle: Qwen math, pinned corpus)"""
import sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src")]
import memory_replay as mr, memory_bank as mb
from retrieval_alignment_core import Index

name, src = sys.argv[1], sys.argv[2]
if len(sys.argv) > 3:
    _, data_b, corpus, _ = mb.load_bundle(sys.argv[3])
    seeds = [r["token_ids"] for r in data_b["corpus"]]
else:
    corpus = mb.load_corpus(mb.MEMORY_CORPUS, mb.MEMORY_CORPUS_SHA256)
    seeds = mr.seed_documents(sys.argv[4] if len(sys.argv) > 4 else
                              "/home/claude/x/w32_frontier_feedback_v2/output/retrieval_alignment_kaggle_input.zip")
man, dat = mr.load_run(src, "fixed2_stop")
out = {}
for k in (2, 3, 4):
    out[f"describe{k}"] = mb.ClusterBank(Index, seeds, corpus, k=k, warm=False).describe(corpus)
for dom in sorted({ex["dataset"] for ex in dat}) + ["all"]:
    sub = dat if dom == "all" else [ex for ex in dat if ex["dataset"] == dom]
    base = mr.replay(man, sub, seeds)
    pct = lambda v: round(100 * (1 - v / base), 2)
    common = mb.common_tokens([d["prompt_tokens"] for d in corpus] + [list(ex["pre"]) for ex in sub])
    row = dict(mem_all=pct(mr.replay(man, sub, seeds, extra_docs=[d["output_tokens"] for d in corpus])),
               sim64=pct(mr.replay(man, sub, seeds, select_bank=mb.SelectBank(Index, seeds, corpus, common, k=64))))
    for k in (2, 3, 4):
        row[f"cluster{k}"] = pct(mr.replay(man, sub, seeds,
                                           select_bank=mb.ClusterBank(Index, seeds, corpus, k=k, warm=False)))
    out[dom] = row
    print(name, dom, row, flush=True)
json.dump(out, open(f"cluster_bank_{name}.json", "w"), indent=1)
print(name, {k: v for k, v in out.items() if k.startswith("describe")})
