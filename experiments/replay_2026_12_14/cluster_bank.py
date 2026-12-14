import sys, json
sys.path.insert(0, "/home/claude/speculative-world-model/scripts"); sys.path.insert(0, "/home/claude/speculative-world-model/src")
import numpy as np, memory_replay as mr, memory_bank as mb
from retrieval_alignment_core import Index
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
src = "/home/claude/bc/full_eval_results_diff"
seeds = mr.seed_documents("/home/claude/x/w32_frontier_feedback_v2/output/retrieval_alignment_kaggle_input.zip")
full = mb.load_corpus(mb.MEMORY_CORPUS, mb.MEMORY_CORPUS_SHA256)
manifest, data = mr.load_run(src, "fixed2_stop")
txt = lambda toks: " ".join(map(str, toks))
vec = TfidfVectorizer(token_pattern=r"\S+", sublinear_tf=True, min_df=2)
X = vec.fit_transform([txt(d["prompt_tokens"]) for d in full])

class ClusterBank:
    """Corpus split once into clusters (k-means on TF-IDF of prompt token ids, no labels); each cluster is a
    prebuilt index (seeds + its documents). A prompt uses the index of its nearest cluster; its output joins it."""
    def __init__(self, k, seed=0):
        self.km = KMeans(n_clusters=k, n_init=5, random_state=seed).fit(X)
        self.banks = []
        for c in range(k):
            b = Index()
            for s in seeds: b.append([], s)
            for d, lab in zip(full, self.km.labels_):
                if lab == c: b.append([], d["output_tokens"])
            self.banks.append(b)
        self.cur = None
    def for_prompt(self, prompt):
        self.cur = int(self.km.predict(vec.transform([txt(prompt)]))[0]); return self.banks[self.cur]
    def add_output(self, prompt, tokens):
        self.banks[self.cur].append([], list(tokens))
out = {}
for dom in ("math500", "gsm8k"):
    sub = [ex for ex in data if ex["dataset"] == dom]
    base = mr.replay(manifest, sub, seeds)
    row = {}
    for k in (2, 4, 8, 16):
        cb = ClusterBank(k)
        sizes = np.bincount(cb.km.labels_)
        r = mr.replay(manifest, sub, seeds, select_bank=cb)
        row[k] = round(100 * (1 - r / base), 2)
        # purity of clusters wrt dataset label (diagnostic only)
        lab = np.array([d["dataset"] for d in full])
        pur = sum(max((lab[cb.km.labels_ == c] == v).sum() for v in set(lab)) for c in range(k)) / len(full)
        print(dom, k, row[k], "sizes", sizes.tolist(), "purity %.2f" % pur, flush=True)
    out[dom] = row
json.dump(out, open("cluster.json", "w"))
