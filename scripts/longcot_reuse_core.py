"""Offline replay for the long chain-of-thought suffix-reuse headroom test.

Everything here is pure Python on token IDs, so it runs on any CPU. The replay is greedy and lossless by
construction: the target's own greedy output is the truth, a drafted token counts only while it equals the
next target token, and every verification step commits the accepted prefix plus one target token.

Two draft sources are replayed:
- the drafter Q, from its teacher-forced argmax on the target trajectory (a greedy chain drafted from a correct
  prefix stops exactly at the first position where Q's argmax differs from the target token);
- a suffix memory: the longest n-gram match of the current context in (a) the trajectory so far and (b) a
  store of earlier trajectories, continued for up to DRAFT tokens.

A step verifies the Q chain plus up to k suffix continuations as one tree and commits the longest accepted
branch plus one token. The quantity reported is committed tokens per verification step.
"""

from bisect import bisect_left
from collections import OrderedDict, defaultdict
import math

DRAFT = 8                     # chain length of every branch
NGRAMS = (8, 6, 4, 3, 2)      # longest match first
CHUNK = 64                    # memory accounting unit (tokens)
CANDIDATES = 64               # most recent matching occurrences considered per lookup
DECAY_PER_1K = 0.97           # utility decay per 1,000 stream tokens


def detect_loop(tokens, min_period=1, max_period=512, min_tail=128, min_repeats=3):
    """Return the shortest period p such that the trajectory ends in >= min_repeats copies of a p-token block.

    Greedy decoding of reasoning models sometimes degenerates into such loops; they inflate suffix reuse, so the
    analysis reports them and the decision uses trajectories without them."""
    n = len(tokens)
    for p in range(min_period, min(max_period, n // min_repeats) + 1):
        run = 0
        i = n - 1
        while i - p >= 0 and tokens[i] == tokens[i - p]:
            run += 1
            i -= 1
        if run + p >= max(min_tail, min_repeats * p):
            return dict(looped=True, period=p, loop_tokens=run + p, start=n - run - p)
    return dict(looped=False, period=None, loop_tokens=0, start=None)


def q_chain(truth, q_top1, t, length=DRAFT):
    """Accepted length of Q's greedy chain drafted at position t from the correct prefix."""
    a = 0
    end = min(len(truth), len(q_top1), t + length)
    while t + a < end and q_top1[t + a] == truth[t + a]:
        a += 1
    return a


def lcp(draft, truth, t):
    a = 0
    while a < len(draft) and t + a < len(truth) and draft[a] == truth[t + a]:
        a += 1
    return a


class StreamIndex:
    """N-gram occurrences of every trajectory, ordered by stream time, built once per stream order."""

    def __init__(self, seqs, order):
        self.seqs = seqs
        self.offsets = {}
        self.table = {n: defaultdict(lambda: ([], [])) for n in NGRAMS}
        base = 0
        for s in order:
            x = seqs[s]
            self.offsets[s] = base
            for e in range(1, len(x)):
                for n in NGRAMS:
                    if e - n < 0:
                        continue
                    times, ends = self.table[n][tuple(x[e - n:e])]
                    times.append(base + e)
                    ends.append((s, e))
            base += len(x)

    def time(self, seq, pos):
        return self.offsets[seq] + pos


class Memory:
    """Cross-request store of finished trajectories, in CHUNK-token units, with a token budget."""

    def __init__(self, budget, evict, future=None):
        self.budget = budget            # None = unbounded
        self.evict = evict              # fifo | lru | util | belady
        self.future = future or {}      # chunk -> sorted stream times of use (Belady reference)
        self.chunks = OrderedDict()     # chunk -> size, insertion order
        self.size = 0
        self.last = {}
        self.score = {}

    def holds(self, chunk):
        return chunk in self.chunks

    def utility(self, chunk, now):
        value, at = self.score.get(chunk, (0.0, now))
        return value * DECAY_PER_1K ** ((now - at) / 1000)

    def credit(self, chunk, accepted, now):
        if accepted > 0:
            self.last[chunk] = now
            self.score[chunk] = (self.utility(chunk, now) + accepted, now)

    def insert(self, seq, length, now):
        if self.budget == 0:
            return
        for c in range(0, math.ceil(length / CHUNK)):
            size = min(CHUNK, length - c * CHUNK)
            self.chunks[(seq, c)] = size
            self.size += size
            self.last.setdefault((seq, c), now)
        while self.budget is not None and self.size > self.budget and self.chunks:
            victim = self.victim(now)
            self.size -= self.chunks.pop(victim)

    def victim(self, now):
        keys = list(self.chunks)
        if self.evict == "fifo":
            return keys[0]
        if self.evict == "lru":
            return min(keys, key=lambda k: self.last.get(k, -1))
        if self.evict == "util":
            return min(keys, key=lambda k: (self.utility(k, now), self.last.get(k, -1)))
        if self.evict == "belady":
            def next_use(k):
                uses = self.future.get(k, ())
                i = bisect_left(uses, now)
                return uses[i] if i < len(uses) else math.inf
            return max(keys, key=lambda k: (next_use(k), -self.last.get(k, -1)))
        raise ValueError(self.evict)


def lookup(index, memory, seq, t, own, mem_on, select, k, truth=None):
    """Up to k distinct suffix continuations for position t of trajectory `seq`.

    Candidates come from the longest n-gram length that has any usable occurrence. `own` makes the trajectory's
    own history usable (prompt-lookup style); `mem_on` makes stored earlier trajectories usable."""
    x = index.seqs[seq]
    now = index.time(seq, t)
    for n in NGRAMS:
        if t - n < 0:
            continue
        entry = index.table[n].get(tuple(x[t - n:t]))
        if not entry:
            continue
        times, ends = entry
        cut = bisect_left(times, now)
        found = []
        for i in reversed(range(max(0, cut - CANDIDATES), cut)):
            s, e = ends[i]
            if s == seq:
                if not own or e >= t:
                    continue
                cont = x[e:min(e + DRAFT, t)]
                origin = None
            else:
                if not mem_on or not memory.holds((s, e // CHUNK)):
                    continue
                y = index.seqs[s]
                cont = []
                p = e
                while p < len(y) and len(cont) < DRAFT and memory.holds((s, p // CHUNK)):
                    cont.append(y[p])
                    p += 1
                origin = (s, e)
            if cont:
                found.append((tuple(cont), origin, len(found)))
        if found:
            return rank(found, memory, select, k, x, t, now)
    return []


def rank(found, memory, select, k, truth, t, now):
    if select == "recent":
        ordered = found
    elif select == "freq":
        count = defaultdict(int)
        for cont, _, _ in found:
            count[cont] += 1
        ordered = sorted(found, key=lambda f: (-count[f[0]], f[2]))
    elif select == "credit":
        def credit_key(item):
            _, origin, recency = item
            score = memory.utility((origin[0], origin[1] // CHUNK), now) if origin else 0.
            return -score, recency
        ordered = sorted(found, key=credit_key)
    elif select == "oracle":
        ordered = sorted(found, key=lambda f: (-lcp(f[0], truth, t), f[2]))
    else:
        raise ValueError(select)
    picked, seen = [], set()
    for cont, origin, _ in ordered:
        if cont not in seen:
            seen.add(cont)
            picked.append((cont, origin))
            if len(picked) == k:
                break
    return picked


def simulate(index, order, q_top1=None, *, use_q=True, k=4, select="recent", own=True, budget=None,
             evict="fifo", future=None, seqs_mask=None):
    """Replay the stream; returns committed tokens per step and the per-chunk use times (for Belady)."""
    memory = Memory(budget, evict, future)
    uses = defaultdict(list)
    steps = tokens = suffix_wins = suffix_tokens = 0
    per_seq = {}
    for seq in order:
        x = index.seqs[seq]
        q = q_top1.get(seq) if (use_q and q_top1 is not None) else None
        s_steps = s_tokens = 0
        t = 1   # the first output token comes from the prefill forward
        while t < len(x):
            a_q = q_chain(x, q, t) if q is not None else 0
            best = a_q
            if k > 0:
                for cont, origin in lookup(index, memory, seq, t, own, budget != 0, select, k):
                    a = lcp(cont, x, t)
                    if origin is not None and a > 0:
                        source, start = origin
                        end = start + a
                        now = index.time(seq, t)
                        for c in range(start // CHUNK, (end - 1) // CHUNK + 1):
                            chunk = (source, c)
                            inside = min(end, (c + 1) * CHUNK) - max(start, c * CHUNK)
                            memory.credit(chunk, inside, now)
                            uses[chunk].append(now)
                    if a > best:
                        best = a
                if best > a_q:
                    suffix_wins += 1
                    suffix_tokens += best - a_q
            commit = min(best + 1, len(x) - t)
            t += commit
            s_steps += 1
            s_tokens += commit
        per_seq[seq] = (s_tokens, s_steps)
        if seqs_mask is None or seq in seqs_mask:
            steps += s_steps
            tokens += s_tokens
        memory.insert(seq, len(x), index.time(seq, len(x)))
    return dict(tokens_per_step=tokens / steps if steps else float("nan"), steps=steps, tokens=tokens,
                suffix_win_steps=suffix_wins, suffix_extra_tokens=suffix_tokens), uses, per_seq


def decide(m, thresholds):
    """Pre-registered go/no-go from the mean metrics of the non-looped trajectories (see the protocol doc)."""
    g1 = m["hybrid_unbounded_recent_k4"] / m["q_only"] - 1
    capacity = []
    for budget, row in m["capacity"].items():
        binds = m["hybrid_unbounded_recent_k4"] / row["fifo"] - 1
        gap = row["belady"] / row["fifo"] - 1
        best_online = max(row["lru"], row["util"]) / row["fifo"] - 1
        capacity.append(dict(budget=budget, binds=binds, belady_gap=gap, online_gap=best_online))
    g2a = [c for c in capacity if c["binds"] >= thresholds["binds"] and c["belady_gap"] >= thresholds["policy_gap"]]
    heuristics = max(m["selection"][s] for s in ("recent", "freq", "credit"))
    g2b = m["selection"]["oracle"] / heuristics - 1
    passed = dict(G1=g1 >= thresholds["reuse"], G2a=bool(g2a), G2b=g2b >= thresholds["selection"])
    return dict(G1_reuse_gain=g1, G2a_capacity=capacity, G2a_budgets_passing=[c["budget"] for c in g2a],
                G2b_selection_gap=g2b, passed=passed,
                go=passed["G1"] and (passed["G2a"] or passed["G2b"]))
