import sys, json, time
sys.path.insert(0, "/home/claude/speculative-world-model/scripts"); sys.path.insert(0, "/home/claude/speculative-world-model/src")
import numpy as np, pandas as pd, memory_replay as mr, memory_bank as mb
from retrieval_alignment_core import Index
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
name, src, bundle = sys.argv[1], sys.argv[2], sys.argv[3]
manifest_b, data_b, corpus, sha = mb.load_bundle(bundle)
seeds = [r["token_ids"] for r in data_b["corpus"]]
logged = pd.read_csv(f"{src}/per_prompt.csv").groupby("arm").draft_forwards.sum().to_dict()
out = {"logged": {k: int(v) for k, v in logged.items()}}
def common_for(pool, sub): return mb.common_tokens([d["prompt_tokens"] for d in pool] + [list(ex["pre"]) for ex in sub])
# 1) own-log replay
own = {}
for arm in ["fixed2_stop", "fixed2_stop+mem_all", "fixed2_stop+mem_sim64"]:
    man, dat = mr.load_run(src, arm)
    if arm == "fixed2_stop": r = mr.replay(man, dat, seeds)
    elif arm.endswith("mem_all"): r = mr.replay(man, dat, seeds, extra_docs=[d["output_tokens"] for d in corpus])
    else: r = mr.replay(man, dat, seeds, select_bank=mb.SelectBank(Index, seeds, corpus, common_for(corpus, dat), k=64))
    own[arm] = r
    print(name, "own", arm, r, "logged", int(logged[arm]), flush=True)
out["own"] = own
# 2) counterfactual from base log, per domain + domain/k/cluster studies
man, dat = mr.load_run(src, "fixed2_stop")
doms = sorted({ex["dataset"] for ex in dat}); cdoms = sorted({d["dataset"] for d in corpus})
txt = lambda t: " ".join(map(str, t))
vec = TfidfVectorizer(token_pattern=r"\S+", sublinear_tf=True, min_df=2); X = vec.fit_transform([txt(d["prompt_tokens"]) for d in corpus])
km = KMeans(n_clusters=2, n_init=5, random_state=0).fit(X)
class ClusterBank:
    def __init__(self):
        self.banks = []
        for c in range(2):
            b = Index()
            for s in seeds: b.append([], s)
            for d, lab in zip(corpus, km.labels_):
                if lab == c: b.append([], d["output_tokens"])
            self.banks.append(b)
    def for_prompt(self, p): self.cur = int(km.predict(vec.transform([txt(p)]))[0]); return self.banks[self.cur]
    def add_output(self, p, t): self.banks[self.cur].append([], list(t))
cf = {}
for dom in doms + ["all"]:
    sub = dat if dom == "all" else [ex for ex in dat if ex["dataset"] == dom]
    base = mr.replay(man, sub, seeds); row = {}
    pct = lambda v: round(100 * (1 - v / base), 2)
    row["mem_all"] = pct(mr.replay(man, sub, seeds, extra_docs=[d["output_tokens"] for d in corpus]))
    for cd in cdoms:
        row["only:" + cd] = pct(mr.replay(man, sub, seeds, extra_docs=[d["output_tokens"] for d in corpus if d["dataset"] == cd]))
    for k in (64, 256, 512):
        row[f"sim{k}"] = pct(mr.replay(man, sub, seeds, select_bank=mb.SelectBank(Index, seeds, corpus, common_for(corpus, sub), k=k)))
    row["cluster2"] = pct(mr.replay(man, sub, seeds, select_bank=ClusterBank()))
    cf[dom] = row
    print(name, dom, row, flush=True)
out["counterfactual"] = cf
lab = np.array([d["dataset"] for d in corpus])
out["cluster_sizes"] = np.bincount(km.labels_).tolist()
out["cluster_purity"] = float(sum(max((lab[km.labels_ == c] == v).sum() for v in set(lab)) for c in range(2)) / len(corpus))
json.dump(out, open(f"bundle_{name}.json", "w"), indent=1)
print(name, "clusters", out["cluster_sizes"], "purity %.2f" % out["cluster_purity"])
