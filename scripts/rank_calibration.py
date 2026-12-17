"""Self-calibrating tree ranking for the drafter's retrieval tree (task 3, docs/MEMORY_E2E_PREDICTIONS.vi.md, P58-P60).

The production tree (retrieval_tree_policy.TreePolicy) ranks a candidate token at a node by its share of the node's
retrieval weight. Here the share is replaced by an estimate of the probability that the drafter's greedy token is this
candidate, read from a count table over a few cheap cells:

    rank at the node, share bucket, depth (0, 1, 2, 3+), number of sources that hit the token (0-3),
    longest matching context (0-4), which kinds of source hit it (request history, store, rejected suffixes)

Each level of the table is smoothed toward the coarser one and the coarsest toward the share itself, so an empty
table ranks exactly like production up to the depth penalty. Labels are free: after every Q packet the drafter's own
greedy tokens say which candidate it would have accepted at each node along its path. Learning is online, so every
decision uses only earlier packets of the same arm.

Outputs do not change: the tree only decides which paths Q checks in one forward; the draft is always Q's greedy chain
and P verifies it as before.
"""
from heapq import heappop, heappush

from retrieval_tree_policy import key_hits

SHARE_BINS = (0.03, 0.07, 0.15, 0.3, 0.5, 0.7, 0.9)
SMOOTHING = 8.


def share_bin(share):
    for i, edge in enumerate(SHARE_BINS):
        if share < edge:
            return i
    return len(SHARE_BINS)


def node_candidates(key, sources, settings, top_k):
    """Production edge weights (retrieval_tree_policy.edge_weights) and, per top-k token, its cell features:
    (rank, share bin, sources hitting it (max 3), longest context n, source-kind bit mask). Same tokens, same order
    as `edge_weights(...).most_common(top_k)`."""
    weights, agree, longest, kinds = {}, {}, {}, {}
    base, backoff = settings.context_base, settings.backoff
    for position, (index, prior) in enumerate(sources):
        n, hits = index.hits(key)
        if not n:
            continue
        factor = prior * base**n
        bit = 1 if position == 0 else (2 if position == 1 else 4)
        for token, prob in hits:
            weights[token] = weights.get(token, 0.) + factor * prob
            agree[token] = agree.get(token, 0) + 1
            if n > longest.get(token, 0):
                longest[token] = n
            kinds[token] = kinds.get(token, 0) | bit
        if backoff and n > 1:
            fb = factor * backoff
            for token, prob in key_hits(index, key[-(n - 1):]):
                weights[token] = weights.get(token, 0.) + fb * prob
    if not weights:
        return ()
    total = sum(weights.values())
    top = sorted(weights.items(), key=lambda kv: -kv[1])[:top_k]
    return [(token, w / total, (rank, share_bin(w / total), min(agree.get(token, 0), 3), longest.get(token, 0),
                                kinds.get(token, 0)))
            for rank, (token, w) in enumerate(top)]


def _levels(f, depth):
    d = depth if depth < 3 else 3
    return ((f[0], f[1]), (f[0], f[1], d), (f[0], f[1], d, f[2], f[3]), (f[0], f[1], d, f[2], f[3], f[4]))


class BucketCalibrator:
    """Hierarchical count table: P(drafter's greedy token is this candidate | cell)."""

    def __init__(self, smoothing=SMOOTHING):
        self.smoothing = smoothing
        self.tables = [{}, {}, {}, {}]
        self.labels = 0

    def score(self, share, f, depth):
        p, m = share, self.smoothing
        for table, key in zip(self.tables, _levels(f, depth)):
            cell = table.get(key)
            if cell is not None:
                p = (cell[0] + m * p) / (cell[1] + m)
        return p

    def update(self, f, depth, hit):
        self.labels += 1
        for table, key in zip(self.tables, _levels(f, depth)):
            cell = table.get(key)
            if cell is None:
                table[key] = [hit, 1]
            else:
                cell[0] += hit
                cell[1] += 1

    def state(self):
        return dict(smoothing=self.smoothing, labels=self.labels,
                    tables=[[(list(k), v[0], v[1]) for k, v in t.items()] for t in self.tables])

    def load(self, state):
        self.smoothing, self.labels = state["smoothing"], state["labels"]
        self.tables = [{tuple(k): [h, n] for k, h, n in t} for t in state["tables"]]
        return self


class CalibratedPolicy:
    """Drop-in for TreePolicy.build in frontier_e2e_core.draft_round, plus `learn` after each Q packet."""

    def __init__(self, settings, calibrator):
        self.settings, self.calibrator = settings, calibrator
        self.nodes = {}

    def _node(self, ctx, path):
        key = (ctx + path)[-4:]
        cached = self.nodes.get((key, bool(path)))
        if cached is None:
            top_k = self.settings.children if path else self.settings.root_children
            cached = self.nodes[key, bool(path)] = node_candidates(key, self.sources, self.settings, top_k)
        return cached

    def build(self, ctx, sources, depth, cache_size, stats):
        self.sources, self.nodes, self.ctx = sources, {}, ctx
        score, width = self.calibrator.score, self.settings.width
        heap, ranked = [], []
        if depth:
            for token, share, f in self._node(ctx, ()):
                heappush(heap, (-score(share, f, 0), (token,)))
        while heap and len(ranked) < width:
            neg, path = heappop(heap)
            ranked.append(path)
            if len(path) < depth and len(ranked) < width:
                mass, d = -neg, len(path)
                for token, share, f in self._node(ctx, path):
                    heappush(heap, (-mass * score(share, f, d), path + (token,)))
        stats[f"width_{width}"] += 1
        return ranked

    def learn(self, greedy, eos):
        """`greedy`: the tokens Q produced in the packet just run, from the packet's root. Every node on Q's path
        gives one label per candidate (1 for Q's token, 0 for the others); the walk stops at the first node whose
        candidates miss Q's token."""
        path, update = (), self.calibrator.update
        for token in greedy:
            if token in eos:
                break
            candidates = self._node(self.ctx, path)
            if not candidates:
                break
            hit, d = False, len(path)
            for candidate, _, f in candidates:
                y = candidate == token
                hit |= y
                update(f, d, int(y))
            if not hit:
                break
            path += (token,)
