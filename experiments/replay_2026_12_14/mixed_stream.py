"""Mixed request stream: Qwen math and Qwen code prompts interleaved (same Q and P, fixed2_stop logs of related_mem and
memory_code), memory = the math corpus + the code corpus (6,000 P outputs). Counterfactual Q packets against no corpus
for: whole corpus, own-domain corpus only (an oracle router), 2/4 unsupervised clusters. Also checks own-log replay
per request. Usage: mixed_stream.py <math run> <code run> <code bundle> [<math seed zip>]"""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src")]
import numpy as np
import memory_bank as mb, memory_replay as mr
from retrieval_alignment_core import Index

math_run, code_run, bundle = sys.argv[1:4]
seed_zip = sys.argv[4] if len(sys.argv) > 4 else "/home/claude/x/w32_frontier_feedback_v2/output/retrieval_alignment_kaggle_input.zip"
man, dm = mr.load_run(math_run, "fixed2_stop")
man_c, dc = mr.load_run(code_run, "fixed2_stop")
assert (man["eos"], man["draft_length"], man["max_new"]) == (man_c["eos"], man_c["draft_length"], man_c["max_new"])
_, data_b, code_corpus, _ = mb.load_bundle(bundle)
seeds = list(mr.seed_documents(seed_zip)) + [r["token_ids"] for r in data_b["corpus"]]
math_corpus = mb.load_corpus(mb.MEMORY_CORPUS, mb.MEMORY_CORPUS_SHA256)
corpus = math_corpus + code_corpus
stream = [x for pair in zip(dm, dc) for x in pair]          # math, code, math, code, ...
out = {"n": len(stream)}

base = mr.replay(man, stream, seeds)
pct = lambda v: round(100 * (1 - v / base), 2)
out["none"] = base
out["mem_all"] = pct(mr.replay(man, stream, seeds, extra_docs=[d["output_tokens"] for d in corpus]))
dom = {id(x): "math" for x in dm} | {id(x): "code" for x in dc}
class Oracle:
    def __init__(self):
        self.banks = {}
        for name, docs in (("math", math_corpus), ("code", code_corpus)):
            b = Index()
            for s in seeds:
                b.append((), s)
            for d in docs:
                b.append((), d["output_tokens"])
            self.banks[name] = b
        self.cur = None
    def for_prompt(self, prompt):
        return self.banks[self.cur]
    def add_output(self, prompt, tokens):
        self.banks[self.cur].append((), tokens)
orc = Oracle()
# replay calls for_prompt with ex["pre"]; route by the example order instead
order = iter([dom[id(x)] for x in stream])
class OracleRouted(Oracle):
    def for_prompt(self, prompt):
        self.cur = next(order)
        return self.banks[self.cur]
out["oracle_domain"] = pct(mr.replay(man, stream, seeds, select_bank=OracleRouted()))
for k in (2, 4):
    cb = mb.ClusterBank(Index, seeds, corpus, k=k, warm=False)
    out[f"cluster{k}"] = pct(mr.replay(man, stream, seeds, select_bank=cb))
    lab = cb.labels
    out[f"cluster{k}_by_dataset"] = cb.describe(corpus)["by_dataset"]
print(json.dumps(out, indent=1))
json.dump(out, open("mixed_stream.json", "w"), indent=1)
