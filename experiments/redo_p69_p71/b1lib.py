
import sys, json, math, random
from collections import deque, Counter
from heapq import heappush, heappop
from dataclasses import replace
R_ = "/home/claude/speculative-world-model"
sys.path[:0] = [R_ + "/scripts", R_ + "/src"]
import memory_bank as mb
from retrieval_tree_policy import TreePolicy, ARMS, edge_weights, key_hits

import json as _json
from collections import defaultdict
from zipfile import ZipFile
class Index:
    def __init__(self):
        self.table = defaultdict(Counter); self.cache = {}
    def append(self, left, ids):
        ctx = list(left[-4:])
        for token in ids:
            for n in range(1, len(ctx) + 1):
                k = tuple(ctx[-n:]); self.table[k][token] += 1; self.cache.pop(k, None)
            ctx = (ctx + [token])[-4:]
    def hits(self, ctx):
        for n in range(min(4, len(ctx)), 0, -1):
            k = ctx[-n:]
            if k not in self.table: continue
            if k not in self.cache:
                counts = self.table[k]; den = sum(counts.values()) + 1
                self.cache[k] = [(t, c / den) for t, c in counts.most_common(8)]
            return n, self.cache[k]
        return 0, ()
class mr:
    @staticmethod
    def seed_documents(archive):
        docs, seen = [], Counter()
        with ZipFile(archive) as z:
            for doc in _json.loads(z.read("retrieval_alignment_data.json"))["corpus"]:
                dom = doc["id"].split(":")[0]
                if seen[dom] < 8: docs.append(tuple(doc["token_ids"])); seen[dom] += 1
        return docs
    @staticmethod
    def load_run(source, arm):
        manifest = _json.load(open(f"{source}/manifest.json"))
        rows = [_json.load(open(f"{source}/rows/{i:03d}.json")) for i in range(len(manifest["prompts"]))]
        assert [p["id"] for p in manifest["prompts"]] == [r["prompt"] for r in rows]
        return manifest, [dict(id=p["id"], dataset=p.get("dataset"), pre=tuple(p["prompt_tokens"]), y=tuple(r["runs"][arm]["tokens"]),
                               rounds=r["runs"][arm]["rounds"]) for p, r in zip(manifest["prompts"], rows)]
    @staticmethod
    def rejected_suffix(pre, y, rd, eos):
        t, a, d = rd["offset"], rd["main_accepted"], tuple(rd["draft"])
        tail = d[a + 1:]; tail = tail[:next((j for j, w in enumerate(tail) if w in eos), len(tail))]
        return (pre + y[:t] + d[:a + 1])[-4:], tail
S = ARMS["w32_backoff"]
D = sys.argv[0] and __import__("os").environ["CS_WORKDIR"] + "/.cache/data"
SEEDS_ZIP = D + "/retrieval_alignment_kaggle_input.zip"
BUNDLES = {"llama": D + "/memory_corpus_llama.zip", "code": D + "/memory_corpus_code.zip"}
RUNS = {"qwen_math": (D + "/full_eval_results_placement", "fuse_only"),
        "qwen_math_f2": (D + "/full_eval_results_qwen", "fixed2_stop"),
        "llama_math": (D + "/full_eval_results_llama_2", "fixed2_stop"),
        "qwen_code": (D + "/full_eval_results_code", "fixed2_stop")}

def setup(name, arm=None):
    run, a = RUNS[name]
    man = json.load(open(f"{run}/manifest.json"))
    if name in ("llama_math", "qwen_code"):
        _, data, memory, sha = mb.load_bundle(BUNDLES["llama" if name.startswith("llama") else "code"])
        assert sha == man["corpus_sha256"]
        seeds = [tuple(d["token_ids"]) for d in data["corpus"]]; corpus = memory
    else:
        seeds = mr.seed_documents(SEEDS_ZIP); corpus = mb.load_corpus()
    docs = [tuple(d["output_tokens"]) for d in corpus]
    return man, seeds, docs, corpus, mr.load_run(run, arm or a)[1]

class Tag:
    def __init__(s, ix, tag): s.ix, s.tag, s.table, s.cache = ix, tag, ix.table, ix.cache
    def hits(s, key): return s.ix.hits(key)

def build_hook(ctx, sources, depth, st, hook, rest):
    heap, ranked = [], []
    def expand(path, mass):
        key = (ctx + path)[-8:]
        w = edge_weights(key, sources, st)
        k = st.children if path else st.root_children
        if hook is not None and len(path) < len(rest) and path == rest[:len(path)]:
            w = hook(w, rest[len(path)], len(path), k, key, sources)
        den = w.total()
        for tok, x in w.most_common(k):
            heappush(heap, (-mass * x / den, path + (tok,)))
    if depth: expand((), 1.)
    while heap and len(ranked) < st.width:
        neg, path = heappop(heap); ranked.append(path)
        if len(path) < depth and len(ranked) < st.width: expand(path, -neg * .85)
    return ranked

def make_packets(width=32, hook=None):
    st = replace(S, width=width)
    def fn(prefix, draft, horizon, sources, eos):
        i = count = 0
        while i < len(draft):
            paths = set(build_hook((prefix + draft[:i])[-8:], sources, horizon - i - 1, st, hook, draft[i:]))
            j = i
            while j + 1 < len(draft) and draft[j] not in eos and draft[i:j + 1] in paths: j += 1
            count += 1; i = j + 1
        return count
    return fn

def present(tok, key, sources, tag):
    k4 = key[-4:]
    return any(s.tag == tag and tok in dict(s.hits(k4)[1]) for s, _ in sources)

def boost(d, tag=None):
    def h(w, tok, depth, k, key, sources):
        if depth < d and tok in dict(w.most_common(k)) and (tag is None or present(tok, key, sources, tag)):
            w = Counter(w); w[tok] = max(w.values()) * 1000.
        return w
    return h

def cover(p):
    def h(w, tok, depth, k, key, sources):
        top = w.most_common(k)
        if tok in dict(top) or (tok * 1000003 + depth * 7919 + int(w.total() * 1000)) % 1000 >= p * 1000: return w
        w = Counter(w); w[tok] = 1. if not top else (top[-1][1] * (0.999 if len(top) < k else 1.0001)); return w
    return h

def per_prompt(man, data, seeds, docs, H=True, Cc=True, X=True, R=True, packets=None, own_recent=4,
               select_bank=None, per_round=False):
    eos = set(man["eos"]); limit = man["draft_length"]; pk = packets or make_packets()
    bank = Index()
    for d in list(seeds) + (list(docs) if Cc else []): bank.append((), d)
    out = []
    for ex in data:
        pre, y = ex["pre"], ex["y"]
        b = select_bank.for_prompt(list(pre)) if select_bank is not None else bank
        hist = Index(); hist.append((), pre)
        recent = deque(maxlen=max(own_recent, 1)); n = []
        for rd in ex["rounds"]:
            t, draft = rd["offset"], tuple(rd["draft"])
            horizon = min(limit, man["max_new"] - t); prefix = pre + y[:t]
            src = []
            if H: src.append((Tag(hist, "H"), 1.0))
            src.append((Tag(b, "B"), 0.75))
            if R and own_recent:
                for age, (ctx, tail) in enumerate(reversed(recent)):
                    ix = Index(); ix.append(ctx, tail); src.append((Tag(ix, "R"), 1.5 * 0.75 ** age))
            n.append(pk(prefix, draft, horizon, src, eos))
            hist.append(prefix[-4:], rd["emitted"])
            suf = mr.rejected_suffix(pre, y, rd, eos)
            if suf[1]: recent.append(suf)
        if select_bank is not None: select_bank.add_output(list(pre), list(y))
        elif X: bank.append((), y)
        out.append(n if per_round else sum(n))
    return out

def logged(data, per_round=False):
    return [[rd["q_packets"] for rd in ex["rounds"]] if per_round else sum(rd["q_packets"] for rd in ex["rounds"]) for ex in data]

SEEDS_ZIP = "/home/claude/x/w32_frontier_feedback_v2/output/retrieval_alignment_kaggle_input.zip"
BUNDLES = {"llama": "/mnt/user-data/uploads/LLM Lab/Speculative World model/memory_corpus_llama.zip",
           "code": "/mnt/user-data/uploads/LLM Lab/Speculative World model/memory_corpus_code.zip"}
RUNS = {"qwen_math": ("/home/claude/pl/res", "fuse_only"), "qwen_math_f2": ("/home/claude/cl/qwen/res", "fixed2_stop"),
        "llama_math": ("/home/claude/cl/llama/res", "fixed2_stop"), "qwen_code": ("/home/claude/cl/code/res", "fixed2_stop")}
