
import sys, json, time, random
from collections import deque
import numpy as np
C = "/root/claude-science-work/claude-042486f3/.cache"
sys.path.insert(0, C)
import b1lib as L, rv3lib as R3

class MergedTable:
    def __init__(s, a, b): s.a, s.b = a, b
    def __contains__(s, k): return k in s.a or k in s.b
    def get(s, k, default=None):
        x, y = s.a.get(k), s.b.get(k)
        if x and y: return x + y
        return x or y or default
class Merged:
    """Index over seeds + earlier outputs (a) plus a document set (b): same counts as one Index built from both."""
    def __init__(s, a, b): s.table, s.cache = MergedTable(a.table, b.table), {}
    def hits(s, ctx):
        for n in range(min(4, len(ctx)), 0, -1):
            k = ctx[-n:]
            if k not in s.table: continue
            if k not in s.cache:
                counts = s.table.get(k); den = sum(counts.values()) + 1
                s.cache[k] = [(t, c / den) for t, c in counts.most_common(8)]
            return n, s.cache[k]
        return 0, ()

def doc_index(docs):
    ix = L.Index()
    for d in docs: ix.append((), d)
    return ix

def count_prompt(man, ex, bank, oracle=False):
    eos = set(man["eos"]); limit = man["draft_length"]; pk = R3.make_packets(oracle=True if oracle else None)
    pre, y = ex["pre"], ex["y"]; hist = L.Index(); hist.append((), pre); recent = deque(maxlen=4); n = 0
    for rd in ex["rounds"]:
        t, draft = rd["offset"], tuple(rd["draft"]); horizon = min(limit, man["max_new"] - t); prefix = pre + y[:t]
        src = [(L.Tag(hist, "H"), 1.0), (L.Tag(bank, "B"), .75)]
        for age, (ctx, tail) in enumerate(reversed(recent)):
            ix = L.Index(); ix.append(ctx, tail); src.append((L.Tag(ix, "R"), 1.5 * .75 ** age))
        n += pk(prefix, draft, horizon, src, eos)
        hist.append(prefix[-4:], rd["emitted"]); suf = L.mr.rejected_suffix(pre, y, rd, eos)
        if suf[1]: recent.append(suf)
    return n

def grams(seq, n=5): return {tuple(seq[i:i + n]) for i in range(len(seq) - n + 1)}

def sample_prompts(data, per=15, seed=0):
    by = {}
    for i, ex in enumerate(data): by.setdefault(ex.get("dataset") or ex["id"].split(":")[0], []).append(i)
    rng = random.Random(seed); pick = []
    for k in sorted(by): pick += rng.sample(by[k], min(per, len(by[k])))
    return sorted(pick)

def run_selection(name, per=15, pool_each=10, K=(3, 10)):
    man, seeds, docs, corpus, data = L.setup(name)
    common = set(L.mb.common_tokens([list(d["prompt_tokens"]) for d in corpus]))
    cprompt = [set(d["prompt_tokens"]) - common for d in corpus]
    dgrams = [grams(d) for d in docs]
    full = doc_index(docs); pick = set(sample_prompts(data, per)); base = L.Index()
    for d in seeds: base.append((), d)
    out = []
    for i, ex in enumerate(data):
        if i in pick:
            t0 = time.time()
            p = set(ex["pre"]) - common
            jac = np.array([len(p & c) / len(p | c) if p | c else 0. for c in cprompt])
            gy = grams(ex["y"]); gq = set().union(*[grams(rd["draft"]) for rd in ex["rounds"]])
            ovp = np.array([len(gy & g) for g in dgrams]); ovq = np.array([len(gq & g) for g in dgrams])
            tops = {"jaccard": [int(j) for j in np.argsort(-jac, kind="stable")[:max(K)]],
                    "p_overlap": [int(j) for j in np.argsort(-ovp, kind="stable")[:max(K)]],
                    "q_overlap": [int(j) for j in np.argsort(-ovq, kind="stable")[:max(K)]]}
            pool = []
            for key in ("jaccard", "p_overlap", "q_overlap"):
                for d in tops[key][:pool_each]:
                    if d not in pool: pool.append(d)
            cnt = lambda sel, oracle=False: count_prompt(man, ex, Merged(base, doc_index([docs[j] for j in sel])), oracle)
            r = dict(dataset_name=name, i=i, id=ex["id"], tokens=len(ex["y"]), pool=pool,
                     none=count_prompt(man, ex, base), full=count_prompt(man, ex, Merged(base, full)),
                     full_oracle=count_prompt(man, ex, Merged(base, full), True), none_oracle=count_prompt(man, ex, base, True))
            for key, order in tops.items():
                for k in K: r[f"{key}_{k}"] = cnt(order[:k])
            sel, rest, path = [], list(pool), []
            for k in range(1, max(K) + 1):
                best, c = min((cnt(sel + [c]), c) for c in rest); sel.append(c); rest.remove(c); path.append(best)
            for k in K: r[f"greedy_{k}"] = path[k - 1]
            r["greedy_path"] = path; r["greedy_set"] = sel; r["greedy_10_oracle"] = cnt(sel, True)
            r["s"] = round(time.time() - t0, 1); out.append(r)
            print(name, i, {k: r[k] for k in ("none", "full", "greedy_3", "greedy_10", "full_oracle")}, r["s"], "s", flush=True)
            json.dump(out, open(f"{C}/redo_step2_{name}.json", "w"))
        base.append((), ex["y"])
    return name, len(out)
