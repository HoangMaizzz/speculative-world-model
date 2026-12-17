
import sys, json, time
from collections import defaultdict, deque
import numpy as np
C = "/root/claude-science-work/claude-042486f3/.cache"
sys.path.insert(0, C)
import b1lib as L
from retrieval_tree_policy import edge_weights
S = L.S
NAMES = ["any", "top", "n", "ent", "share", "run"]

def sources_iter(man, data, seeds, docs, Cc):
    eos = set(man["eos"]); bank = L.Index()
    for d in list(seeds) + (list(docs) if Cc else []): bank.append((), d)
    for ri, ex in enumerate(data):
        pre, y = ex["pre"], ex["y"]; hist = L.Index(); hist.append((), pre); recent = deque(maxlen=4)
        for rd in ex["rounds"]:
            t, draft = rd["offset"], tuple(rd["draft"]); prefix = pre + y[:t]
            src = [(L.Tag(hist, "H"), 1.0), (L.Tag(bank, "B"), .75)]
            for age, (ctx, tail) in enumerate(reversed(recent)):
                ix = L.Index(); ix.append(ctx, tail); src.append((L.Tag(ix, "R"), 1.5 * .75 ** age))
            yield ri, t, prefix, draft, src, eos
            hist.append(prefix[-4:], rd["emitted"]); suf = L.mr.rejected_suffix(pre, y, rd, eos)
            if suf[1]: recent.append(suf)
        bank.append((), y)

def pathfeat(man, data, seeds, docs, Cc, window=None):
    """Original jobB features (coverage along Q's draft). window=W: only rounds that start before committed token W."""
    acc = defaultdict(lambda: defaultdict(list))
    for ri, t, prefix, draft, src, eos in sources_iter(man, data, seeds, docs, Cc):
        if window is not None and t >= window: continue
        run = 0; a = acc[ri]
        for q, tok in enumerate(draft):
            if tok in eos: break
            w = edge_weights((prefix + draft[:q])[-8:], src, S)
            if not w:
                for k in ("any", "top", "n"): a[k].append(0)
                a["ent"].append(0.); a["share"].append(0.); a["run"].append(0); run = 0; continue
            tot = w.total(); sh = np.array(list(w.values())) / tot; top = dict(w.most_common(6))
            a["any"].append(tok in w); a["top"].append(tok in top); a["n"].append(len(w))
            a["ent"].append(float(-(sh * np.log(sh)).sum())); a["share"].append(w.get(tok, 0.) / tot)
            run = run + 1 if tok in top else 0; a["run"].append(run)
    return np.array([[np.mean(acc[i][k]) if acc[i][k] else 0. for k in NAMES] for i in range(len(data))])

def similarity(data, corpus):
    common = set(L.mb.common_tokens([list(d["prompt_tokens"]) for d in corpus]))
    cs = [set(d["prompt_tokens"]) - common for d in corpus]
    return np.array([max((len((set(ex["pre"]) - common) & c) / len((set(ex["pre"]) - common) | c) if (set(ex["pre"]) - common) | c else 0.)
                         for c in cs) for ex in data])

def features(name, window=32):
    man, seeds, docs, corpus, data = L.setup(name)
    n0 = L.per_prompt(man, data, seeds, docs, Cc=False, per_round=True); n1 = L.per_prompt(man, data, seeds, docs, Cc=True, per_round=True)
    toks = np.array([len(e["y"]) for e in data], float)
    V = np.array([sum(a) - sum(b) for a, b in zip(n0, n1)]) / toks
    late_tok = np.array([max(len(e["y"]) - window, 0) for e in data], float)
    late = np.array([sum(x for x, rd in zip(a, e["rounds"]) if rd["offset"] >= window) - sum(x for x, rd in zip(b, e["rounds"]) if rd["offset"] >= window)
                     for a, b, e in zip(n0, n1, data)], float)
    Vlate = np.where(late_tok > 0, late / np.maximum(late_tok, 1), np.nan)
    f0, f1 = pathfeat(man, data, seeds, docs, False), pathfeat(man, data, seeds, docs, True)
    e0, e1 = pathfeat(man, data, seeds, docs, False, window), pathfeat(man, data, seeds, docs, True, window)
    dom = np.array([e.get("dataset") or e["id"].split(":")[0] for e in data])
    out = dict(V=V, Vlate=Vlate, d=f1 - f0, early=e1 - e0, sim=similarity(data, corpus), dom=dom)
    np.savez(f"{C}/redo_step5_{name}.npz", **out)
    return name
