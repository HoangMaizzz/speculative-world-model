"""Is the W32 tree limited by sibling ranking or by budget allocation? (post hoc, CPU; prompted by CalTree, 2612.31111)

Four trees, all of 32 nodes over the same top-6 children, counted on the drafts logged by fixed2_fcost+mem_all:
  base        production scores
  siblings    at every node on the draft's path the right child, if among the six, trades scores with the top child:
              perfect sibling ranking, score values and hence allocation unchanged
  allocation  sibling order unchanged, but the budget is spent only where needed: a path costs the sum of the ranks of its
              tokens, so it goes on until that sum passes 32
  both        the right child comes first and all budget goes to the right path (the "perfect ranking" ceiling of the report)
The last three use the draft itself, so they are ceilings, not methods. Conditional replay; hedge nodes not simulated.
usage: rank_vs_allocation.py OUT.json"""
from collections import Counter, deque
from heapq import heappop, heappush
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

from round_value import ARM, ROOT, SESSIONS, Store, corpora

WIDTH = 32
TREES = ("base", "siblings", "allocation", "both")


def children(ctx, sources):
    weights = Counter()
    for store, prior in sources:
        key = ctx[-4:]
        while key and key not in store.d:
            key = key[1:]
        if key:
            factor = prior * 4**len(key)
            for token, p in store.scores(key):
                weights[token] += factor * p
            if len(key) > 1:
                for token, p in store.scores(key[1:]):
                    weights[token] += factor * .35 * p
    total = weights.total()
    return [(token, value / total) for token, value in weights.most_common(6)]


def packets(ctx, draft, limit, sources, eos, tree, ranks=None):
    """Q packets for the draft. ranks: collects the rank of the right child at each path node (base only)."""
    i = calls = 0
    while i < len(draft):
        j, budget = i, limit - i - 1
        if tree in ("base", "siblings"):
            heap = []

            def grow(path, mass):
                kids = children((ctx + draft[:i] + path)[-4:], sources)
                if path == draft[i:i+len(path)] and i + len(path) < len(draft):
                    at = next((n for n, (token, _) in enumerate(kids) if token == draft[i+len(path)]), None)
                    if ranks is not None:
                        ranks[at] += 1
                    if tree == "siblings" and at:
                        (top, p), (right, r) = kids[0], kids[at]
                        kids[0], kids[at] = (right, p), (top, r)
                for token, p in kids:
                    heappush(heap, (-mass * p, path + (token,)))
            if budget > 0:
                grow((), 1.)
            for _ in range(WIDTH):
                if not heap or j + 1 >= len(draft) or draft[j] in eos:
                    break
                neg, path = heappop(heap)
                j += path == draft[i:j+1]
                if len(path) < budget:
                    grow(path, -neg * .85)
        else:
            spent = 0
            while j + 1 < len(draft) and draft[j] not in eos and j - i < budget:
                at = next((n for n, (token, _) in enumerate(children((ctx + draft[:j])[-4:], sources)) if token == draft[j]), None)
                spent += WIDTH + 1 if at is None else 1 if tree == "both" else at + 1
                if spent > WIDTH:
                    break
                j += 1
        i, calls = j + 1, calls + 1
    return calls


def session(name, stored):
    seeds, docs = corpora(name)
    with ZipFile(ROOT/"experiments"/SESSIONS[name]) as z:
        manifest = json.loads(z.read("manifest.json"))
        rows = [json.loads(z.read(f"rows/{i:03}.json")) for i in range(len(manifest["prompts"]))]
    eos, bank, table, ranks = set(manifest["eos"]), Store(), np.zeros((len(rows), len(TREES))), Counter()
    for text in seeds + (docs if stored else []):
        bank.extend((), text)
    for p, (info, row) in enumerate(zip(manifest["prompts"], rows, strict=True)):
        run, context, history, recent = row["runs"][ARM], tuple(info["prompt_tokens"]), Store(), deque(maxlen=4)
        history.extend((), context)
        for rnd in run["rounds"]:
            draft, m = tuple(rnd["draft"]), rnd["main_accepted"]
            limit = min(manifest["draft_length"], manifest["max_new"] - rnd["offset"])
            sources = [(history, 1.), (bank, .75)] + [(s, 1.5 * .75**i) for i, s in enumerate(reversed(recent))]
            for t, tree in enumerate(TREES):
                table[p, t] += packets(context[-4:], draft, limit, sources, eos, tree, ranks if tree == "base" else None)
            tail = draft[m+1:]
            tail = tail[:next((i for i, t in enumerate(tail) if t in eos), len(tail))]
            if tail:
                store = Store()
                store.extend(context + draft[:m+1], tail)
                recent.append(store)
            history.extend(context, rnd["emitted"])
            context += tuple(rnd["emitted"])
        bank.extend((), run["tokens"])
    n = len(rows)
    boot = np.random.default_rng(20261223).multinomial(n, [1/n]*n, 10_000) @ table
    total, seen = table.sum(0), sum(ranks.values())
    saved = {tree: [round(float(100*(1 - total[t]/total[0])), 1), *np.percentile(100*(1 - boot[:, t]/boot[:, 0]), [2.5, 97.5]).round(1).tolist()]
             for t, tree in enumerate(TREES) if t}
    return dict(packets=dict(zip(TREES, map(int, total))), saved_pct=saved,
                right_child_rank_pct={"1": round(100*ranks[0]/seen, 1), "2-6": round(100*sum(ranks[r] for r in range(1, 6))/seen, 1),
                                      "not among six": round(100*ranks[None]/seen, 1)})


if __name__ == "__main__":
    result = {}
    for workload in SESSIONS:
        result[workload] = session(workload, True)
        print(workload, json.dumps(result[workload]), flush=True)
    Path(sys.argv[1]).write_text(json.dumps(result, indent=1) + "\n")
