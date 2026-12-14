import sys, json
sys.path.insert(0, "/home/claude/speculative-world-model/scripts"); sys.path.insert(0, "/home/claude/speculative-world-model/src")
import memory_replay as mr, memory_bank as mb
from retrieval_alignment_core import Index
src = "/home/claude/bc/full_eval_results_diff"
seeds = mr.seed_documents("/home/claude/x/w32_frontier_feedback_v2/output/retrieval_alignment_kaggle_input.zip")
full = mb.load_corpus(mb.MEMORY_CORPUS, mb.MEMORY_CORPUS_SHA256)
import gzip
raw = [json.loads(l) for l in gzip.open(mb.MEMORY_CORPUS, "rt")]
mbpp = [r for r in raw if r["dataset"] == "mbpp" and r["output_tokens"]]
manifest, data = mr.load_run(src, "fixed2_stop")
res = {}
for dom in ("math500", "gsm8k"):
    sub = [ex for ex in data if ex["dataset"] == dom]
    base = mr.replay(manifest, sub, seeds)
    row = {"base": base}
    pools = {"math_train": [d for d in full if d["dataset"] == "math_train"],
             "gsm8k_train": [d for d in full if d["dataset"] == "gsm8k_train"],
             "both": full, "both+mbpp": full + mbpp}
    for name, pool in pools.items():
        row[name] = mr.replay(manifest, sub, seeds, extra_docs=[d["output_tokens"] for d in pool])
    for name in ("both", "both+mbpp"):
        pool = pools[name]
        common = mb.common_tokens([d["prompt_tokens"] for d in pool] + [list(ex["pre"]) for ex in sub])
        row["sim64:" + name] = mr.replay(manifest, sub, seeds, select_bank=mb.SelectBank(Index, seeds, pool, common, k=64))
    res[dom] = {k: (v, round(100 * (1 - v / base), 2)) for k, v in row.items()}
    print(dom, {k: v[1] for k, v in res[dom].items()}, flush=True)
json.dump(res, open("domain_shift.json", "w"), indent=1)
