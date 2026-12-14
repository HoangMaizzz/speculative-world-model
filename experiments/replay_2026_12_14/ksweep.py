import sys, json
sys.path.insert(0, "/home/claude/speculative-world-model/scripts"); sys.path.insert(0, "/home/claude/speculative-world-model/src")
import memory_replay as mr, memory_bank as mb
from retrieval_alignment_core import Index
src = "/home/claude/bc/full_eval_results_diff"
seeds = mr.seed_documents("/home/claude/x/w32_frontier_feedback_v2/output/retrieval_alignment_kaggle_input.zip")
full = mb.load_corpus(mb.MEMORY_CORPUS, mb.MEMORY_CORPUS_SHA256)
manifest, data = mr.load_run(src, "fixed2_stop")
out = {}
for dom in ("math500", "gsm8k"):
    sub = [ex for ex in data if ex["dataset"] == dom]
    base = mr.replay(manifest, sub, seeds)
    common = mb.common_tokens([d["prompt_tokens"] for d in full] + [list(ex["pre"]) for ex in sub])
    row = {}
    for k in (64, 256, 512, 1024):
        r = mr.replay(manifest, sub, seeds, select_bank=mb.SelectBank(Index, seeds, full, common, k=k))
        row[k] = round(100 * (1 - r / base), 2)
    out[dom] = row
    print(dom, row, flush=True)
json.dump(out, open("ksweep.json", "w"))
