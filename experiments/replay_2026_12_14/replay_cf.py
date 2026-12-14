import sys, time
sys.path.insert(0, "/home/claude/speculative-world-model/scripts"); sys.path.insert(0, "/home/claude/speculative-world-model/src")
import pandas as pd, memory_replay as mr, memory_bank as mb
from retrieval_alignment_core import Index
src = sys.argv[1]
logged = pd.read_csv(f"{src}/per_prompt.csv").groupby("arm").draft_forwards.sum().to_dict()
seeds = mr.seed_documents("/home/claude/x/w32_frontier_feedback_v2/output/retrieval_alignment_kaggle_input.zip")
corpus = mb.load_corpus(mb.MEMORY_CORPUS, mb.MEMORY_CORPUS_SHA256)
manifest, data = mr.load_run(src, "fixed2_stop")
base = mr.replay(manifest, data, seeds)
allr = mr.replay(manifest, data, seeds, extra_docs=[d["output_tokens"] for d in corpus])
common = mb.common_tokens([d["prompt_tokens"] for d in corpus] + [list(ex["pre"]) for ex in data])
s64 = mr.replay(manifest, data, seeds, select_bank=mb.SelectBank(Index, seeds, corpus, common, k=64))
b = logged["fixed2_stop"]
print("counterfactual from fixed2_stop log: cut mem_all %.1f%% sim64 %.1f%%" % (100*(1-allr/base), 100*(1-s64/base)))
print("measured on GPU:                     cut mem_all %.1f%% sim64 %.1f%%" % (100*(1-logged['fixed2_stop+mem_all']/b), 100*(1-logged['fixed2_stop+mem_sim64']/b)))
print("retention replay %.0f%% GPU %.0f%%" % (100*(base-s64)/(base-allr), 100*(b-logged['fixed2_stop+mem_sim64'])/(b-logged['fixed2_stop+mem_all'])))
