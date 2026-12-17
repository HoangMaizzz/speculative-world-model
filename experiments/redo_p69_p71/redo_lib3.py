
import sys, json, time
from collections import Counter
from heapq import heappush, heappop
from dataclasses import replace
C = "/root/claude-science-work/claude-042486f3/.cache"
sys.path.insert(0, C)
import b1lib as L, rv3lib as R3
from retrieval_tree_policy import edge_weights
S = R3.S

def build(ctx, sources, depth, hook, rest):
    heap, ranked = [], []
    def expand(path, mass):
        w = edge_weights((ctx + path)[-8:], sources, S)
        k = S.children if path else S.root_children
        if hook is not None and len(path) < len(rest) and path == rest[:len(path)]:
            w = hook(w, rest[len(path)], len(path), k)
        den = w.total()
        for tok, x in w.most_common(k):
            if x <= 0: continue          # zero-weight placebo candidates never enter the tree (as on GPU)
            heappush(heap, (-mass * x / den, path + (tok,)))
    if depth: expand((), 1.)
    while heap and len(ranked) < S.width:
        neg, path = heappop(heap); ranked.append(path)
        if len(path) < depth and len(ranked) < S.width: expand(path, -neg * .85)
    return ranked

def classifier(causes, hook=None):
    def fn(prefix, draft, horizon, sources, eos):
        i = count = 0
        while i < len(draft):
            depth = horizon - i - 1; ctx = (prefix + draft[:i])[-8:]
            paths = set(build(ctx, sources, depth, hook, draft[i:]))
            j = i
            while j + 1 < len(draft) and draft[j] not in eos and draft[i:j + 1] in paths: j += 1
            # why did the packet stop at draft[j]?
            if j + 1 >= len(draft) or draft[j] in eos or j - i >= depth:
                causes["end"] += 1
            else:
                path, tok = draft[i:j], draft[j]
                w = edge_weights((ctx + path)[-8:], sources, S)
                if hook is not None: w = hook(w, tok, len(path), S.children if path else S.root_children)
                k = S.children if path else S.root_children
                top = [t for t, x in w.most_common(k) if x > 0]
                causes["raw_miss" if w.get(tok, 0) <= 0 else ("prune_miss" if tok not in top else "rank_miss")] += 1
            count += 1; i = j + 1
        return count
    return fn

CONDITIONS = {"clean": (None, None), "decoy_w0": ((3, 0.), None), "decoy_half": ((3, .5), None), "decoy_full": ((3, 1.), None),
              "cover_half": (None, .5), "cover_full": (None, 1.)}

def run_step3(name):
    man, seeds, docs, data = R3.setup(name)
    toks = sum(len(ex["y"]) for ex in data); out = {"tokens": toks}
    for cond, (dec, cov) in CONDITIONS.items():
        causes = Counter(); t0 = time.time()
        hook = R3.cover(cov) if cov else None
        wrap = (lambda ix, m=dec[0], a=dec[1]: R3.Distract(ix, m, a)) if dec else None
        n = R3.per_prompt(man, data, seeds, docs, packets=classifier(causes, hook), wrap=wrap)
        out[cond] = dict(packets=sum(n), per_prompt=n, causes=dict(causes), s=round(time.time() - t0))
        print(name, cond, sum(n), dict(causes), out[cond]["s"], "s", flush=True)
    json.dump(out, open(f"{C}/redo_step3_{name}.json", "w"))
    return name
