"""Document subset optimization, source ablations and coverage on archived drafts."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import combinations
import argparse
import random

import numpy as np

from experiments_common import (
    SETTINGS, archive, documents, output_csv, populated, round_costs, round_states, seed_docs,
)
from check_replay import count_packets

class CombinedStore:
    """Merge seed, selected and earlier-output counts on demand in insertion order."""
    def __init__(self, components):
        self.components = components
        self.d = self
        self.memo = {}

    def __contains__(self, key):
        return any(key in c.d for c in self.components)

    def scores(self, key):
        if key not in self.memo:
            counts = Counter()
            for component in self.components:
                counts.update(component.d.get(key, {}))
            self.memo[key] = [(tok, count/(1+counts.total())) for tok,count in counts.most_common(8)]
        return self.memo[key]

def ngrams(tokens, width):
    return list(zip(*(tokens[i:] for i in range(width))))

def round_grams(info, run):
    prompt = tuple(info["prompt_tokens"])
    output = tuple(run["tokens"])
    grams = []
    ends = []
    for rnd in run["rounds"]:
        ctx = (prompt + output[:rnd["offset"]])[-4:]
        grams.extend(ngrams(ctx + tuple(rnd["draft"]), 5))
        ends.append(len(grams))
    return grams, ends

def similarity(query, doc):
    return len(query & doc) / max(1, len(query | doc))

def select_docs(task):
    name, n = task
    suite, arm, filename = SETTINGS[name]
    manifest, rows = archive(suite)
    docs = documents(filename)
    ds_grams = [set(ngrams(d["output_tokens"], 5)) for d in docs]
    ds_tokens = [set(d["prompt_tokens"]) for d in docs]
    word_count = Counter(t for d in ds_tokens for t in d)
    common = {t for t, c in word_count.items() if c > .3 * len(docs)}
    ds_tokens = [x - common for x in ds_tokens]
    choose = {}
    prng = random.Random(317)
    for group in sorted({p["dataset"] for p in manifest["prompts"]}):
        ids = [i for i, p in enumerate(manifest["prompts"]) if p["dataset"] == group]
        choose.update({i: True for i in prng.sample(ids, min(n, len(ids)))})
    past = populated([])
    seeds = populated(seed_docs(filename))
    corpus = populated(d["output_tokens"] for d in docs)
    eos = set(manifest["eos"])
    result = []
    for i, (info, row) in enumerate(zip(manifest["prompts"], rows, strict=True)):
        run = row["runs"][arm]
        if i not in choose:
            past.extend((),run["tokens"])
            continue
        q, _ = round_grams(info, run)
        q, p = set(q), set(ngrams(run["tokens"], 5))
        query = set(info["prompt_tokens"]) - common
        styles = [
            sorted(range(len(docs)), key=lambda j: -len(p & ds_grams[j])),
            sorted(range(len(docs)), key=lambda j: -len(q & ds_grams[j])),
            sorted(range(len(docs)), key=lambda j: -similarity(query, ds_tokens[j])),
        ]
        pool = list(dict.fromkeys(idx for triplet in zip(*styles) for idx in triplet))[:10]
        subset_list = list(combinations(sorted(pool), 3))
        assert len(subset_list) == 120
        c_p, c_q, c_j = [
            tuple(sorted([j for j in top if j in pool][:3])) for top in styles
        ]
        configs = subset_list + [()]
        singles = {j:populated([docs[j]["output_tokens"]]) for j in pool}
        banks = [CombinedStore([seeds,*(singles[j] for j in sub),past]) for sub in configs]
        full = CombinedStore([seeds,corpus,past])
        banks.append(full)
        costs = np.zeros((len(banks), 2), dtype=int)
        for _, ctx, draft, horizon, hist, recent in round_states(info, run, manifest):
            suffix = [(s, 1.5 * .75**age) for age, s in enumerate(recent)]
            for b, store in enumerate(banks):
                policy = [(hist, 1.0), (store, .75)] + suffix
                costs[b] += round_costs(ctx, draft, horizon, policy, eos, ("production", "oracle"))
        assert (costs[:,0] >= costs[:,1]).all()
        top_p, top_q, top_j = (subset_list.index(c) for c in (c_p, c_q, c_j))
        best = costs[:-2,0].argmin()
        result.append(dict(setting=name, prompt=info["id"], dataset=info["dataset"],
                           subset_count=len(subset_list), pool=" ".join(docs[j]["id"] for j in pool),
                           selected=" ".join(docs[j]["id"] for j in subset_list[best]),
                           no_corpus=costs[-2,0], full=costs[-1,0], full_oracle=costs[-1,1],
                           random_mean=round(costs[:-2,0].mean(), 6),
                           jaccard=costs[top_j,0], p_overlap=costs[top_p,0], q_overlap=costs[top_q,0],
                           jaccard_oracle=costs[top_j,1], p_oracle=costs[top_p,1], q_oracle=costs[top_q,1],
                           best_documents=costs[best,0], oracle_on_best_documents=costs[best,1],
                           joint_oracle=costs[:-2,1].min()))
        past.extend((),run["tokens"])
        output_csv(f"c2_selection_{name}.csv", result)
        print("selection", name, len(result), "/", len(choose), flush=True)
    return name, len(result)

def compute_sources(name):
    suite, arm, filename = SETTINGS[name]
    manifest, rows = archive(suite)
    docs = documents(filename)
    train = [d["output_tokens"] for d in docs]
    seeds = seed_docs(filename)
    banks = [populated(x) for x in (seeds, seeds + train, seeds, seeds + train)]
    # Bits H,C,R,O: history, external corpus, rejected suffix, online outputs.
    eos = set(manifest["eos"])
    freq = Counter(t for d in docs for t in set(d["prompt_tokens"]))
    common = {t for t,c in freq.items() if c > .3*len(docs)}
    doc_words = [set(d["prompt_tokens"]) - common for d in docs]
    corpus = populated(train)
    results = []
    for i, (info, row) in enumerate(zip(manifest["prompts"], rows, strict=True)):
        run = row["runs"][arm]
        costs = [0] * 16
        q_all, p_all, prefix = [], [], []
        rest_none = rest_full = 0
        rounds = 0
        for rnd, ctx, draft, horizon, hist, recent in round_states(info, run, manifest):
            suffix = [(s, 1.5 * .75**age) for age, s in enumerate(recent)]
            calls = []
            for mask in range(16):
                bank = banks[((mask >> 1) & 1) + 2 * ((mask >> 3) & 1)]
                policy = ([(hist, 1.0)] if mask & 1 else []) + [(bank, .75)]
                if mask & 4:
                    policy += suffix
                calls.append(count_packets(ctx, draft, horizon, policy, eos))
                costs[mask] += calls[-1]
            if len(q_all) >= 32:
                rest_none += calls[13]
                rest_full += calls[15]
            end = len(q_all)
            q_all.extend(ngrams(ctx + draft, 5))
            p_all.extend(ngrams(ctx + tuple(rnd["emitted"]), 5))
            if end < 32:
                # Stop at the round boundary. Its complete Q prefix is observable
                # before the remaining-round outcome starts.
                prefix.extend(ngrams(ctx + draft, 5))
                rounds += 1
        for bank in banks[2:]:
            bank.extend((), run["tokens"])
        def coverage(grams):
            hit = top = 0
            for gram in grams:
                counts = corpus.d.get(gram[:4])
                if counts:
                    hit += gram[4] in counts
                    top += counts.most_common(1)[0][0] == gram[4]
            return hit / max(len(grams), 1), top / max(len(grams), 1)

        q_hit, q_top = coverage(q_all)
        p_hit, p_top = coverage(p_all)
        prefix_hit, prefix_top = coverage(prefix)
        query = set(info["prompt_tokens"]) - common
        q_total = sum(r["q_packets"] for r in run["rounds"])
        results.append(dict(setting=name, prompt=info["id"], dataset=info["dataset"],
                            position=i, observed_packets=q_total, observed_forwards=run["counts"]["draft_forwards"],
                            prefix_rounds=rounds, prefix_positions=len(prefix), suffix_no_corpus=rest_none,
                            suffix_with_corpus=rest_full, jaccard=max(similarity(query,d) for d in doc_words),
                            q_hit=q_hit, q_top=q_top, p_hit=p_hit, p_top=p_top, prefix_hit=prefix_hit,
                            prefix_top=prefix_top, **{f"q{mask:02}":costs[mask] for mask in range(16)}))
        if (i+1) % 50 == 0:
            print("sources", name, i+1, "/", len(rows), flush=True)
    output_csv(f"c2_sources_{name}.csv", results)
    return name, len(results)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment", choices=["selection", "sources"])
    parser.add_argument("settings", nargs="+", choices=list(SETTINGS))
    parser.add_argument("--per-domain", type=int, default=8)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=len(args.settings)) as pool:
        future = [
            pool.submit(select_docs, (name,args.per_domain))
            if args.experiment == "selection" else pool.submit(compute_sources, name)
            for name in args.settings
        ]
        for done in as_completed(future):
            print(done.result(), flush=True)

if __name__ == "__main__":
    main()
