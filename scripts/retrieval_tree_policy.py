"""Training-free retrieval and online Q-top1 cache for packed greedy drafting."""

from collections import Counter, OrderedDict
from dataclasses import dataclass
from heapq import heappop, heappush
from time import perf_counter


@dataclass(frozen=True)
class Settings:
    width: int = 16
    backoff: float = 0.
    children: int = 6
    root_children: int = 6
    context_base: int = 4
    max_depth: int | None = None
    harvest: str = "none"
    rescue: bool = False
    adaptive: bool = False


ARMS = {
    "w16": Settings(),
    "w24": Settings(width=24),
    "w32": Settings(width=32),
    "w16_backoff": Settings(backoff=.35),
    "w32_backoff": Settings(width=32, backoff=.35),
    "w32_backoff_observe": Settings(width=32, backoff=.35, harvest="all"),
    "w32_backoff_rescue_greedy": Settings(width=32, backoff=.35, harvest="greedy", rescue=True),
    "w32_backoff_rescue_all": Settings(width=32, backoff=.35, harvest="all", rescue=True),
    "adaptive_backoff": Settings(width=32, backoff=.35, adaptive=True),
}

REPLAY_CONTROLS = {
    "top8": Settings(children=8, root_children=8),
    "root12": Settings(root_children=12),
    "context2": Settings(context_base=2),
    "greedy_cache": Settings(harvest="greedy", rescue=True),
    "depth2": Settings(max_depth=2),
    "depth4": Settings(max_depth=4),
    "all_prompt_suffix": Settings(),
}


def key_hits(index, key):
    if key not in index.cache:
        counts = index.table.get(key)
        if not counts:
            return ()
        denom = counts.total() + 1
        index.cache[key] = [(token, count / denom) for token, count in counts.most_common(8)]
    return index.cache[key]


def edge_weights(ctx, sources, settings):
    weights = Counter()
    key = ctx[-4:]
    for index, prior in sources:
        n, hits = index.hits(key)
        factor = prior * settings.context_base**n
        for token, prob in hits:
            weights[token] += factor * prob
        if settings.backoff and n > 1:
            for token, prob in key_hits(index, key[-(n - 1):]):
                weights[token] += factor * settings.backoff * prob
    return weights


class RescueCache:
    """Bounded, per-prompt memory. Use prior causal top1 observations only."""

    def __init__(self, capacity=4096):
        self.capacity = capacity
        self.entries = OrderedDict()

    def observe(self, ctx, token, off_path):
        for length in (4, 8):
            if len(ctx) < length:
                continue
            key = ctx[-length:]
            current = self.entries.pop(key, None)
            if current is None:
                value = (token, 1, off_path)
            elif current[0] == token:
                value = (token, min(8, current[1] + 1), off_path and current[2])
            elif current[1] > 1:
                value = (current[0], current[1] - 1, current[2])
            else:
                continue
            self.entries[key] = value
            if len(self.entries) > self.capacity:
                self.entries.popitem(last=False)

    def candidate(self, ctx):
        for length, minimum in ((8, 1), (4, 2)):
            if len(ctx) >= length:
                entry = self.entries.get(ctx[-length:])
                if entry is not None and entry[1] >= minimum:
                    return entry
        return None


class TreePolicy:
    def __init__(self, settings, latency_curve=(), export=False):
        self.settings = settings
        self.curve = latency_curve
        self.export = export
        self.cache = RescueCache() if settings.rescue or export else None
        self.harvest = settings.harvest != "none"
        self.packets = []

    def build(self, ctx, sources, depth, cache_size, stats):
        settings = self.settings
        if settings.max_depth is not None:
            depth = min(depth, settings.max_depth)
        heap, ranked = [], []

        def expand(path, mass):
            key = (ctx + path)[-8:]
            weights = edge_weights(key, sources, settings)
            top_k = settings.children if path else settings.root_children
            if settings.rescue:
                cached = self.cache.candidate(key)
                if cached is not None:
                    stats["rescue_cache_hits"] += 1
                    token, support, off_path = cached
                    largest = max(weights.values(), default=0.)
                    top = dict(weights.most_common(top_k))
                    if token not in top and (largest < .8 * weights.total() or not weights or support >= 2):
                        stats.update(rescue_candidates=1, rescue_off_path_candidates=off_path)
                        weights[token] = max(weights[token], .65 * largest if largest else 1.)
            denominator = weights.total()
            for token, weight in weights.most_common(top_k):
                if weight <= 0:     # zero-weight placebo candidates (P65) never enter the tree
                    continue
                heappush(heap, (-mass * weight / denominator, path + (token,)))

        if depth:
            expand((), 1.)
        while heap and len(ranked) < settings.width:
            neg, path = heappop(heap)
            ranked.append((path, -neg / (.85 ** (len(path) - 1))))
            if len(path) < depth and len(ranked) < settings.width:
                expand(path, -neg * .85)
        budget = settings.width
        if settings.adaptive and ranked:
            options = sorted({min(n, len(ranked)) for n in (8, 16, 24, 32)})
            budget = max(options, key=lambda n: (
                (1. + sum(mass for _, mass in ranked[:n])) / self.latency(cache_size, n), -n))
        stats[f"width_{budget}"] += 1
        return [path for path, _ in ranked[:budget]]

    def latency(self, cache_size, nodes):
        if not self.curve:
            raise ValueError("Adaptive tree requires a measured latency curve")
        bucket = min(self.curve, key=lambda x: abs(x["cache_length"] - cache_size))
        points = bucket["ms_by_width"]
        width = min(points, key=lambda n: abs(int(n) - nodes))
        return points[width]

    def observe(self, ctx, paths, top1, keep, start, end, stats):
        kept = set(keep)
        stats.update(q_top1_greedy_rows=len(kept), q_top1_off_path_rows=len(paths) + 1 - len(kept))
        if self.export:
            started = perf_counter()
            self.packets.append(dict(start=start, end=end, context=ctx, paths=paths, top1=top1, keep=keep))
            stats["q_trace_capture_ms"] += 1000 * (perf_counter() - started)
        if self.cache is not None:
            started = perf_counter()
            self.cache.observe(ctx, top1[0], False)
            for i, path in enumerate(paths, 1):
                off_path = i not in kept
                if not off_path or self.settings.harvest == "all":
                    self.cache.observe((ctx + path)[-8:], top1[i], off_path)
            stats["q_cache_update_ms"] += 1000 * (perf_counter() - started)

    def take_packets(self):
        packets, self.packets = self.packets, []
        return packets
