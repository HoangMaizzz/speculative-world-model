"""Near-duplicate check between eval prompts (from a run's fixed2_stop log) and the memory corpus: max TF-IDF cosine
of each eval prompt to any corpus prompt, and the largest share of an eval output's 8-grams found in one corpus output.
Usage: near_duplicates.py <name> <run folder> [<memory_corpus.zip>]"""
import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src")]
import memory_bank as mb, memory_replay as mr

name, src = sys.argv[1], sys.argv[2]
corpus = mb.load_bundle(sys.argv[3])[2] if len(sys.argv) > 3 else mb.load_corpus(mb.MEMORY_CORPUS, mb.MEMORY_CORPUS_SHA256)
man, data = mr.load_run(src, "fixed2_stop")
space = mb.TfidfSpace([d["prompt_tokens"] for d in corpus])
indptr, ind, val = space.matrix([d["prompt_tokens"] for d in corpus])
D = np.zeros((len(corpus), space.dim))
for i in range(len(corpus)):
    D[i, ind[indptr[i]:indptr[i + 1]]] = val[indptr[i]:indptr[i + 1]]
grams = defaultdict(set)
for j, d in enumerate(corpus):
    o = d["output_tokens"]
    for i in range(len(o) - 7):
        grams[tuple(o[i:i + 8])].add(j)
rows = []
for ex in data:
    c, v = space.row(list(ex["pre"]))
    sim = D[:, c] @ v if len(c) else np.zeros(len(corpus))
    y = list(ex["y"]); g = [tuple(y[i:i + 8]) for i in range(len(y) - 7)]
    cnt = defaultdict(int)
    for x in g:
        for j in grams.get(x, ()):
            cnt[j] += 1
    best = max(cnt.values()) / len(g) if cnt and g else 0.0
    rows.append(dict(domain=ex["dataset"], prompt=ex.get("prompt", ""), max_cos=float(sim.max()),
                     nearest=corpus[int(sim.argmax())]["id"], out8=best))
out = {}
for dom in sorted({r["domain"] for r in rows}):
    r = [x for x in rows if x["domain"] == dom]
    c = np.array([x["max_cos"] for x in r]); o = np.array([x["out8"] for x in r])
    out[dom] = dict(n=len(r), cos_median=round(float(np.median(c)), 3), cos_p95=round(float(np.quantile(c, .95)), 3),
                    cos_ge_0_9=int((c >= .9).sum()), cos_ge_0_8=int((c >= .8).sum()),
                    out8_median=round(float(np.median(o)), 3), out8_ge_0_5=int((o >= .5).sum()),
                    top=sorted(r, key=lambda x: -x["max_cos"])[:3])
json.dump(out, open(f"near_dup_{name}.json", "w"), indent=1)
for dom, v in out.items():
    print(name, dom, {k: v[k] for k in v if k != "top"}, [(t["max_cos"].__round__(3), round(t["out8"], 2), t["nearest"]) for t in v["top"]])
