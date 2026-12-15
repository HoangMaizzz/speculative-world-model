"""Is memory inside the drafter's own check risk-free? Same 200 Qwen math prompts (fixed2_stop log of a run), memory =
clean corpus (3,000 P outputs) plus noise. Two placements of the same memory:

  in-drafter (W32): exact replay of Q packets; the draft text is Q's greedy by construction, so P calls cannot change
                    (decisions held fixed, as in every counterfactual replay).
  as-drafter (REST / SuffixDecoding style): the draft is read from memory. Simulated exactly for greedy P, whose output y
                    is known: at each P call the drafter proposes a chain (or a tree of `width` chains) by taking the most
                    frequent continuation of the longest matching 4..1-token context in memory + this request's history;
                    P accepts the longest prefix that matches y and adds one token. Counts P calls.

Noise kinds (each 3,000 documents, added to the clean corpus):
  offdomain  Qwen code outputs (Self-OSS + MBPP) from the code bundle
  corrupt10 / corrupt30  clean outputs with 10% / 30% of tokens replaced by tokens drawn from the corpus unigram
  random     uniform random sequences over the corpus vocabulary, same lengths
Usage: noisy_memory.py <math run> <code bundle> [<seed zip>]  ->  noisy_memory.json"""
import json, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src")]
import memory_bank as mb, memory_replay as mr  # noqa: E402

run, bundle = sys.argv[1:3]
seed_zip = sys.argv[3] if len(sys.argv) > 3 and sys.argv[3] != "majority" else "/home/claude/x/w32_frontier_feedback_v2/output/retrieval_alignment_kaggle_input.zip"
man, data = mr.load_run(run, "fixed2_stop")
seeds = mr.seed_documents(seed_zip)
clean = [d["output_tokens"] for d in mb.load_corpus(mb.MEMORY_CORPUS, mb.MEMORY_CORPUS_SHA256)]
code = [d["output_tokens"] for d in mb.load_bundle(bundle)[2]]
rng = np.random.default_rng(0)
uni = Counter(t for d in clean for t in d)
vocab, freq = np.array(list(uni)), np.array(list(uni.values()), float)
freq /= freq.sum()


def corrupt(docs, p):
    out = []
    for d in docs:
        d = np.array(d)
        mask = rng.random(len(d)) < p
        d[mask] = rng.choice(vocab, mask.sum(), p=freq)
        out.append(d.tolist())
    return out


noise = {"none": [], "offdomain": code[:3000], "corrupt10": corrupt(clean, .10), "corrupt30": corrupt(clean, .30),
         "random": [rng.choice(vocab, len(d)).tolist() for d in clean]}


if len(sys.argv) > 3 and sys.argv[-1] == "majority":   # noise outvotes the clean copy: 3 corrupted copies per doc
    noise = {"none": [], "corrupt30x3": corrupt(clean, .30) + corrupt(clean, .30) + corrupt(clean, .30)}
    if sys.argv[3] == "majority":
        seed_zip = "/home/claude/x/w32_frontier_feedback_v2/output/retrieval_alignment_kaggle_input.zip"


class NGram:
    def __init__(self, docs, n=4):
        self.n, self.t = n, [defaultdict(Counter) for _ in range(n + 1)]
        for d in docs:
            self.add(d)

    def add(self, d):
        for k in range(1, self.n + 1):
            tk = self.t[k]
            for i in range(k, len(d)):
                tk[tuple(d[i - k:i])][d[i]] += 1

    def next(self, ctx, top=1):
        for k in range(self.n, 0, -1):
            c = self.t[k].get(tuple(ctx[-k:])) if len(ctx) >= k else None
            if c:
                return [x for x, _ in c.most_common(top)]
        return []


def as_drafter(memory_docs, width=1, limit=16):
    """P calls when the draft is read from memory (chain if width 1, else `width` chains from the top first tokens)."""
    store = NGram(list(seeds) + memory_docs)
    calls = toks = acc = 0
    for ex in data:
        pre, y = list(ex["pre"]), list(ex["y"])
        hist = NGram([pre])
        t = 0
        while t < len(y):
            ctx = pre + y[:t]
            firsts = (hist.next(ctx, width) or store.next(ctx, width))[:width] or [None]
            best = 0
            for f in firsts:
                draft, c = [], ctx
                tok = f
                while tok is not None and len(draft) < min(limit, len(y) - t):
                    draft.append(tok)
                    c = c + [tok]
                    nxt = hist.next(c) or store.next(c)
                    tok = nxt[0] if nxt else None
                a = 0
                while a < len(draft) and draft[a] == y[t + a]:
                    a += 1
                best = max(best, a)
            step = min(best + 1, len(y) - t)
            hist.add(ctx[-4:] + y[t:t + step])
            t += step
            calls += 1
            acc += best
        toks += len(y)
        store.add(y)                      # cross-request memory, as SuffixDecoding / online REST keep
    return dict(p_calls=calls, p_calls_per_token=calls / toks, accepted_per_call=acc / calls)


out = {"prompts": len(data), "tokens": int(sum(len(ex["y"]) for ex in data))}
base_q = mr.replay(man, data, seeds)
clean_q = mr.replay(man, data, seeds, extra_docs=clean)
for kind, docs in noise.items():
    mem = clean + docs
    q = mr.replay(man, data, seeds, extra_docs=mem) if kind != "none" else clean_q
    row = dict(w32_q_packets=q, w32_q_vs_clean_pct=round(100 * (q / clean_q - 1), 2),
               w32_q_saving_vs_no_corpus_pct=round(100 * (1 - q / base_q), 2))
    for w in (1, 4):
        r = as_drafter(mem, width=w)
        row[f"as_drafter_w{w}"] = {k: round(v, 4) for k, v in r.items()}
    out[kind] = row
    print(kind, json.dumps(row), flush=True)
out["no_corpus_w32_q_packets"] = base_q
for w in (1, 4):
    out[f"no_corpus_as_drafter_w{w}"] = {k: round(v, 4) for k, v in as_drafter([], width=w).items()}
json.dump(out, open("noisy_memory_majority.json" if sys.argv[-1] == "majority" else "noisy_memory.json", "w"), indent=1)
print(json.dumps(out, indent=1))
