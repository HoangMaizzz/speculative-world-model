import sys, json, numpy as np, pandas as pd
sys.path[:0]=["/home/claude/speculative-world-model/scripts","/home/claude/speculative-world-model/src"]
import memory_bank as mb, memory_replay as mr
name, src, runs = sys.argv[1], sys.argv[2], sys.argv[4:]
corpus = mb.load_bundle(sys.argv[3])[2] if sys.argv[3] != "-" else mb.load_corpus(mb.MEMORY_CORPUS, mb.MEMORY_CORPUS_SHA256)
man, data = mr.load_run(src, "fixed2_stop")
space = mb.TfidfSpace([d["prompt_tokens"] for d in corpus]); ip, ind, val = space.matrix([d["prompt_tokens"] for d in corpus])
D = np.zeros((len(corpus), space.dim))
for i in range(len(corpus)): D[i, ind[ip[i]:ip[i+1]]] = val[ip[i]:ip[i+1]]
cos = {}
for ex in data:
    c, v = space.row(list(ex["pre"])); cos[ex["id"]] = float((D[:, c] @ v).max()) if len(c) else 0.
for r in runs:
    p = pd.read_csv(f"{r}/per_prompt.csv"); p["cos"] = p.prompt.map(cos)
    for dom in sorted(p.dataset.unique()):
        q = p[p.dataset == dom]
        for label, mask in (("tất cả", q.cos >= -1), ("bỏ cos≥0,8", q.cos < .8)):
            s = q[mask].groupby("arm").sum(numeric_only=True)
            b = s.loc["fixed2_stop"]
            res = {a.split("+")[1]: (round(b.wall_ms/s.loc[a].wall_ms, 3), round(100*(1-s.loc[a].draft_forwards/b.draft_forwards), 1))
                   for a in s.index if a.startswith("fixed2_stop+")}
            print(name, r.split("/")[-2] if r.endswith("res") else r.split("/")[-1], dom, label, int(mask.sum()), res)
