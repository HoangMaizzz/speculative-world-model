"""Which quantity decides what a memory document is worth to the drafter? Per eval prompt and per static memory
(none / MATH-train only / GSM8K-train only / both), from the fixed2_stop log of a run:
  prompt_sim   mean TF-IDF cosine between the prompt and its 16 nearest corpus prompts in that memory
  cover_any    share of output positions t whose 4-token context y[t-4:t] occurs in the memory followed by y[t]
  cover_top1   the same, but y[t] must be the most frequent continuation of that context in the memory
  ambiguity    mean number of distinct continuations stored under the contexts the output visits
  saved        Q packets saved against no corpus (exact replay, own rejected suffixes and history kept, no
               cross-request accumulation so that each prompt sees the same static memory)
Usage: continuation_relevance.py <run folder> [<seed zip>]  -> continuation_relevance.json"""
import json
import sys
from collections import Counter, defaultdict, deque
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src")]
import memory_bank as mb  # noqa: E402
import memory_replay as mr  # noqa: E402
from retrieval_alignment_core import Index  # noqa: E402

SEEDS = "/home/claude/x/w32_frontier_feedback_v2/output/retrieval_alignment_kaggle_input.zip"


def per_prompt_packets(man, data, seeds, docs):
    eos, limit = set(man["eos"]), man["draft_length"]
    bank = Index()
    for doc in list(seeds) + [tuple(d) for d in docs]:
        bank.append((), doc)
    out = []
    for ex in data:
        pre, y, total = ex["pre"], ex["y"], 0
        history = Index()
        history.append((), pre)
        recent = deque(maxlen=4)
        for rd in ex["rounds"]:
            t, draft = rd["offset"], tuple(rd["draft"])
            prefix = pre + y[:t]
            sources = [(history, 1.0), (bank, 0.75)]
            for age, (ctx, tail) in enumerate(reversed(recent)):
                ix = Index()
                ix.append(ctx, tail)
                sources.append((ix, 1.5 * 0.75 ** age))
            total += mr.packets(prefix, draft, min(limit, man["max_new"] - t), sources, eos, mr.POLICY)
            history.append(prefix[-4:], rd["emitted"])
            suffix = mr.rejected_suffix(pre, y, rd, eos)
            if suffix[1]:
                recent.append(suffix)
        out.append(total)
    return np.array(out)


def ngram_table(docs, n=4):
    table = defaultdict(Counter)
    for d in docs:
        for i in range(n, len(d)):
            table[tuple(d[i - n:i])][d[i]] += 1
    return table


def coverage(y, table, n=4):
    hits = top1 = 0
    amb = []
    for t in range(n, len(y)):
        c = table.get(tuple(y[t - n:t]))
        if not c:
            continue
        amb.append(len(c))
        if y[t] in c:
            hits += 1
            top1 += c.most_common(1)[0][0] == y[t]
    m = max(len(y) - n, 1)
    return hits / m, top1 / m, float(np.mean(amb)) if amb else 0.0


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    src = sys.argv[1]
    if len(sys.argv) > 2 and sys.argv[2].endswith(".zip") and "memory_corpus" in sys.argv[2]:
        _, data_b, corpus, _ = mb.load_bundle(sys.argv[2])
        seeds = [r["token_ids"] for r in data_b["corpus"]]
    else:
        seeds = mr.seed_documents(sys.argv[2] if len(sys.argv) > 2 else SEEDS)
        corpus = mb.load_corpus(mb.MEMORY_CORPUS, mb.MEMORY_CORPUS_SHA256)
    man, data = mr.load_run(src, "fixed2_stop")
    tag = sys.argv[3] if len(sys.argv) > 3 else "qwen"
    space = mb.TfidfSpace([d["prompt_tokens"] for d in corpus])
    P = space.matrix([d["prompt_tokens"] for d in corpus])
    dense = np.zeros((len(corpus), space.dim))
    for i in range(len(corpus)):
        dense[i, P[1][P[0][i]:P[0][i + 1]]] = P[2][P[0][i]:P[0][i + 1]]
    names = sorted({d["dataset"] for d in corpus})
    memories = {n: [d for d in corpus if d["dataset"] == n] for n in names} | {"all": corpus}
    idx = {k: np.array([i for i, d in enumerate(corpus) if d["dataset"] == k]) if k != "all" else np.arange(len(corpus))
           for k in memories}
    base = per_prompt_packets(man, data, seeds, [])
    res = {"n_prompts": len(data), "base_packets": int(base.sum()), "memories": {}}
    rows = []
    for k, docs in memories.items():
        saved = base - per_prompt_packets(man, data, seeds, [d["output_tokens"] for d in docs])
        table = ngram_table([d["output_tokens"] for d in docs])
        for i, ex in enumerate(data):
            cols, vals = space.row(list(ex["pre"]))
            sims = dense[idx[k]][:, cols] @ vals if len(cols) else np.zeros(len(idx[k]))
            cov, top1, amb = coverage(list(ex["y"]), table)
            rows.append(dict(memory=k, domain=ex["dataset"], prompt_sim=float(np.sort(sims)[-16:].mean()),
                             cover_any=cov, cover_top1=top1, ambiguity=amb, saved=int(saved[i]),
                             saved_frac=float(saved[i] / max(base[i], 1))))
        print(k, "saved", int(saved.sum()), flush=True)
    for k in memories:
        for dom in sorted({ex["dataset"] for ex in data}) + ["all"]:
            r = [x for x in rows if x["memory"] == k and (dom == "all" or x["domain"] == dom)]
            v = lambda f: np.array([x[f] for x in r])  # noqa: E731
            res["memories"][f"{k}/{dom}"] = dict(
                saved_pct=round(100 * v("saved").sum() / sum(base[i] for i, ex in enumerate(data)
                                                            if dom == "all" or ex["dataset"] == dom), 2),
                prompt_sim=round(float(v("prompt_sim").mean()), 3), cover_any=round(float(v("cover_any").mean()), 3),
                cover_top1=round(float(v("cover_top1").mean()), 3), ambiguity=round(float(v("ambiguity").mean()), 2),
                rho_sim_saved=round(spearman(v("prompt_sim"), v("saved_frac")), 3),
                rho_cover_saved=round(spearman(v("cover_any"), v("saved_frac")), 3),
                rho_top1_saved=round(spearman(v("cover_top1"), v("saved_frac")), 3),
                rho_sim_cover=round(spearman(v("prompt_sim"), v("cover_any")), 3))
    # pooled over all (prompt, memory) pairs: which predictor explains saved_frac best
    v = lambda f: np.array([x[f] for x in rows])  # noqa: E731
    X = {f: v(f) for f in ("prompt_sim", "cover_any", "cover_top1")}
    yv = v("saved_frac")
    def r2(fs):
        A = np.column_stack([np.ones(len(yv))] + [X[f] for f in fs])
        coef, *_ = np.linalg.lstsq(A, yv, rcond=None)
        return round(float(1 - ((yv - A @ coef) ** 2).sum() / ((yv - yv.mean()) ** 2).sum()), 3)
    res["pooled_r2"] = {"+".join(fs): r2(fs) for fs in (["prompt_sim"], ["cover_any"], ["cover_top1"],
                                                         ["prompt_sim", "cover_any"], ["cover_any", "cover_top1"])}
    json.dump(res, open(f"continuation_relevance_{tag}.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
