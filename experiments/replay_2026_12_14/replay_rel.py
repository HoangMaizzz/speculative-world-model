import sys, json, time
sys.path.insert(0, "/home/claude/speculative-world-model/scripts"); sys.path.insert(0, "/home/claude/speculative-world-model/src")
import pandas as pd, memory_replay as mr, memory_bank as mb
from retrieval_alignment_core import Index
src = sys.argv[1]
pp = pd.read_csv(f"{src}/per_prompt.csv")
logged = pp.groupby("arm").draft_forwards.sum().to_dict()
seeds = mr.seed_documents("/home/claude/x/w32_frontier_feedback_v2/output/retrieval_alignment_kaggle_input.zip")
corpus = mb.load_corpus(mb.MEMORY_CORPUS, mb.MEMORY_CORPUS_SHA256)
out = {}
for arm in ["fixed2_stop", "fixed2_stop+mem_all", "fixed2_stop+mem_sim64"]:
    manifest, data = mr.load_run(src, arm)
    t = time.perf_counter()
    if arm == "fixed2_stop":
        r = mr.replay(manifest, data, seeds)
    elif arm.endswith("mem_all"):
        r = mr.replay(manifest, data, seeds, extra_docs=[d["output_tokens"] for d in corpus])
    else:
        common = mb.common_tokens([d["prompt_tokens"] for d in corpus] + [list(ex["pre"]) for ex in data])
        r = mr.replay(manifest, data, seeds, select_bank=mb.SelectBank(Index, seeds, corpus, common, k=64))
    out[arm] = (r, int(logged[arm]))
    print(arm, "replay", r, "logged", int(logged[arm]), "%.0fs" % (time.perf_counter() - t), flush=True)
