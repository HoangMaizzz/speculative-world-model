
import sys, json
from collections import deque, Counter
from heapq import heappush, heappop
from dataclasses import replace
sys.path[:0] = ["/home/claude/speculative-world-model/scripts", "/home/claude/speculative-world-model/src"]
import memory_replay as mr, memory_bank as mb
from retrieval_tree_policy import TreePolicy, ARMS, edge_weights
from retrieval_alignment_core import Index
S = ARMS["w32_backoff"]
SEEDS_ZIP = "/home/claude/x/w32_frontier_feedback_v2/output/retrieval_alignment_kaggle_input.zip"
BUNDLES = {"llama": "/mnt/user-data/uploads/LLM Lab/Speculative World model/memory_corpus_llama.zip",
           "code": "/mnt/user-data/uploads/LLM Lab/Speculative World model/memory_corpus_code.zip"}
RUNS = {"qwen_math": ("/home/claude/pl/res", "fuse_only"), "llama_math": ("/home/claude/cl/llama/res", "fixed2_stop"),
        "qwen_code": ("/home/claude/cl/code/res", "fixed2_stop"), "qwen_math_f2": ("/home/claude/cl/qwen/res", "fixed2_stop")}

def setup(name):
    run, arm = RUNS[name]
    man = json.load(open(f"{run}/manifest.json"))
    if name in ("llama_math", "qwen_code"):
        bman, data, memory, sha = mb.load_bundle(BUNDLES[name.split("_")[0] if name.startswith("llama") else "code"])
        assert sha == man["corpus_sha256"], (sha, man["corpus_sha256"])
        seeds = [tuple(d["token_ids"]) for d in data["corpus"]]
        docs = [tuple(r["output_tokens"]) for r in memory]
    else:
        seeds = mr.seed_documents(SEEDS_ZIP)
        docs = [tuple(d["output_tokens"]) for d in mb.load_corpus()]
    data = mr.load_run(run, arm)[1]
    return man, seeds, docs, data

def build_hook(ctx, sources, depth, st, hook, rest):
    heap, ranked = [], []
    def expand(path, mass):
        w = edge_weights((ctx + path)[-8:], sources, st)
        k = st.children if path else st.root_children
        if hook is not None and len(path) < len(rest) and path == rest[:len(path)]:
            w = hook(w, rest[len(path)], len(path), k)
        den = w.total()
        for tok, x in w.most_common(k):
            heappush(heap, (-mass * x / den, path + (tok,)))
    if depth:
        expand((), 1.)
    while heap and len(ranked) < st.width:
        neg, path = heappop(heap)
        ranked.append(path)
        if len(path) < depth and len(ranked) < st.width:
            expand(path, -neg * .85)
    return ranked

def make_packets(width=32, hook=None, chain=False, oracle=None):
    st = replace(S, width=width) if not chain else replace(S, width=width, children=1, root_children=1)
    def fn(prefix, draft, horizon, sources, eos):
        i = count = 0
        while i < len(draft):
            if oracle is None:
                paths = set(build_hook((prefix + draft[:i])[-8:], sources, horizon - i - 1, st, hook, draft[i:]))
                j = i
                while j + 1 < len(draft) and draft[j] not in eos and draft[i:j + 1] in paths:
                    j += 1
            else:  # perfect ranking among the candidates the production tree considers
                depth = horizon - i - 1; path, j = (), i
                while j + 1 < len(draft) and draft[j] not in eos and len(path) < depth:
                    w = edge_weights((prefix + draft[:i] + path)[-8:], sources, S)
                    if draft[j] not in dict(w.most_common(S.children if path else S.root_children)):
                        break
                    path += (draft[j],); j += 1
            count += 1; i = j + 1
        return count
    return fn

def boost(d):
    def h(w, tok, depth, k):
        if depth < d and tok in dict(w.most_common(k)):
            w = Counter(w); w[tok] = max(w.values()) * 1000.
        return w
    return h

def cover(p):
    def h(w, tok, depth, k):
        top = w.most_common(k)
        if tok in dict(top) or (tok * 1000003 + depth * 7919 + int(w.total() * 1000)) % 1000 >= p * 1000:
            return w
        w = Counter(w)
        w[tok] = 1. if not top else (top[-1][1] * (0.999 if len(top) < k else 1.0001))
        return w
    return h

class Distract:
    def __init__(self, ix, m, alpha):
        self.ix, self.table, self.cache, self.m, self.alpha = ix, ix.table, ix.cache, m, alpha
    def hits(self, key):
        n, h = self.ix.hits(key)
        if not h: return n, h
        return n, list(h) + [(-(j + 1), self.alpha * h[0][1]) for j in range(self.m)]

def per_prompt(man, data, seeds, docs, H=True, C=True, X=True, R=True, packets=None, wrap=None, bank_fn=None):
    eos = set(man["eos"]); limit = man["draft_length"]; pk = packets or make_packets()
    bank = Index()
    for d in list(seeds) + (list(docs) if C else []):
        bank.append((), d)
    out = []
    for ri, ex in enumerate(data):
        b = bank_fn(ri) if bank_fn else bank
        pre, y = ex["pre"], ex["y"]
        hist = Index(); hist.append((), pre)
        recent = deque(maxlen=4); n = 0
        for rd in ex["rounds"]:
            t, draft = rd["offset"], tuple(rd["draft"])
            horizon = min(limit, man["max_new"] - t); prefix = pre + y[:t]
            src = []
            if H: src.append((hist, 1.0))
            src.append((b, 0.75))
            if R:
                for age, (ctx, tail) in enumerate(reversed(recent)):
                    ix = Index(); ix.append(ctx, tail); src.append((ix, 1.5 * 0.75 ** age))
            if wrap is not None: src = [(wrap(ix), w) for ix, w in src]
            n += pk(prefix, draft, horizon, src, eos)
            hist.append(prefix[-4:], rd["emitted"])
            suf = mr.rejected_suffix(pre, y, rd, eos)
            if suf[1]: recent.append(suf)
        if X and not bank_fn: bank.append((), y)
        out.append(n)
    return out

def logged(data):
    return [sum(rd["q_packets"] for rd in ex["rounds"]) for ex in data]
