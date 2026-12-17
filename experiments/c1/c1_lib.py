
"""C1 evidence: cross-arm conditional replay in both directions, per prompt, on every GPU trace pair (W1 of the 17/12 mock review)."""
import sys, json
from collections import deque
C = "/root/claude-science-work/claude-042486f3/.cache"
sys.path.insert(0, C)
import b1lib as L, rv3lib as R3

FAMILY = {"qwen_math": "qwen_math", "llama_math": "llama_math", "qwen_code": "qwen_code"}
PAIRS = [  # trace, folder, family key, arm without corpus, arm with corpus, stopping
    ("placement Qwen math", "/home/claude/pl/res", "qwen_math", "fuse_only", "fuse_only+mem_all", "fixed horizon 16"),
    ("placement Qwen math", "/home/claude/pl/res", "qwen_math", "fuse_stop", "fuse_stop+mem_all", "cost stop"),
    ("cluster Qwen math", "/home/claude/cl/qwen/res", "qwen_math", "fixed2_stop", "fixed2_stop+mem_all", "cost stop"),
    ("cluster Llama math", "/home/claude/cl/llama/res", "llama_math", "fixed2_stop", "fixed2_stop+mem_all", "cost stop"),
    ("cluster Qwen code", "/home/claude/cl/code/res", "qwen_code", "fixed2_stop", "fixed2_stop+mem_all", "cost stop"),
    ("round 3 Qwen math", "/home/claude/m1/x", "qwen_math", "fixed2_stop", "fixed2_stop+mem_all", "cost stop"),
]
_cache = {}
def corpus(fam):
    if fam not in _cache:
        man, seeds, docs, corpus_, data = L.setup(fam); _cache[fam] = (seeds, docs)
    return _cache[fam]

def replay(man, data, seeds, docs, with_corpus):
    """Q packets per round when the logged drafts are rebuilt with the production W32 tree and the given store."""
    eos = set(man["eos"]); limit = man["draft_length"]; pk = R3.make_packets()
    bank = L.Index()
    for d in list(seeds) + (list(docs) if with_corpus else []): bank.append((), d)
    out = []
    for ex in data:
        pre, y = ex["pre"], ex["y"]; hist = L.Index(); hist.append((), pre); recent = deque(maxlen=4); per = []
        for rd in ex["rounds"]:
            t, draft = rd["offset"], tuple(rd["draft"]); horizon = min(limit, man["max_new"] - t); prefix = pre + y[:t]
            src = [(hist, 1.0), (bank, 0.75)]
            for age, (ctx, tail) in enumerate(reversed(recent)):
                ix = L.Index(); ix.append(ctx, tail); src.append((ix, 1.5 * 0.75 ** age))
            per.append(pk(prefix, draft, horizon, src, eos))
            hist.append(prefix[-4:], rd["emitted"]); suf = L.mr.rejected_suffix(pre, y, rd, eos)
            if suf[1]: recent.append(suf)
        bank.append((), y); out.append(per)
    return out

def run_pair(i):
    trace, folder, fam, a0, a1, stop = PAIRS[i]
    man = json.load(open(f"{folder}/manifest.json"))
    seeds, docs = corpus(fam)
    d0 = L.mr.load_run(folder, a0)[1]; d1 = L.mr.load_run(folder, a1)[1]
    log0 = [[rd["q_packets"] for rd in e["rounds"]] for e in d0]; log1 = [[rd["q_packets"] for rd in e["rounds"]] for e in d1]
    self0 = replay(man, d0, seeds, docs, False); self1 = replay(man, d1, seeds, docs, True)
    fwd = replay(man, d0, seeds, docs, True)    # predict the corpus arm from the no-corpus trace
    bwd = replay(man, d1, seeds, docs, False)   # predict the no-corpus arm from the corpus trace
    rows = []
    for k in range(len(d0)):
        same_tokens = d0[k]["y"] == d1[k]["y"]
        same_rounds = [(r["offset"], tuple(r["draft"])) for r in d0[k]["rounds"]] == [(r["offset"], tuple(r["draft"])) for r in d1[k]["rounds"]]
        rows.append(dict(prompt=d0[k]["id"], tokens0=len(d0[k]["y"]), tokens1=len(d1[k]["y"]), same_output=same_tokens, same_rounds=same_rounds,
                         first_round_len_equal=len(d0[k]["rounds"][0]["draft"]) == len(d1[k]["rounds"][0]["draft"]),
                         log0=sum(log0[k]), log1=sum(log1[k]), self0=sum(self0[k]), self1=sum(self1[k]), fwd=sum(fwd[k]), bwd=sum(bwd[k]),
                         self0_rounds_exact=sum(a == b for a, b in zip(self0[k], log0[k])), self1_rounds_exact=sum(a == b for a, b in zip(self1[k], log1[k])),
                         rounds0=len(log0[k]), rounds1=len(log1[k])))
    out = dict(trace=trace, folder=folder, arm0=a0, arm1=a1, stop=stop, rows=rows)
    json.dump(out, open(f"{C}/c1_pair_{i}.json", "w"))
    return i
