"""E3: the same retrieval source used inside the drafter (Q), offered to the target (P), or both.

Every arm drafts with the W32 multi-source tree and the cost stop rule (frontier_e2e_core, routing "fuse", no hedge
nodes), and sends P the main draft plus up to `nodes` side nodes retrieved for P. Only the source under test is switched:
  q     the source is visible to the tree inside Q's forward pass (fewer Q packets for the same draft)
  p     the source is visible to the side tree that P verifies (P may accept more tokens per call)
  skip  P-side retrieval may also replace Q: when the text just written matches an earlier passage and copying its
        continuation is expected to beat a normal round in tokens per ms, the copy goes straight to P and Q is not run
All background sources stay on for both sides in every arm. Output is P's greedy output in every arm.

The skip arms follow the idea of DraftBridge (2612.23924): retrieval joins the tree P verifies, and the neural drafter is
skipped on cost. This is our own implementation inside this decoder, not the authors' code."""

from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from heapq import heappop, heappush
from math import ceil
from time import perf_counter

from consensus_tree_core import sync
from frontier_e2e_core import DRAFT, WIDTH, Handoff, draft_round, verify
from retrieval_alignment_core import Index, LiveTarget, ids_tensor, longest_prefix
from retrieval_tree_policy import ARMS as TREE_ARMS, TreePolicy, edge_weights

SETTINGS = TREE_ARMS["w32_backoff"]
COPY = 32            # longest continuation copied to P in a skipped round, and the longest match length counted
KEY = 3              # shortest match that is looked up
RECENT = 64          # occurrences of the key examined, latest first
PRIOR_WEIGHT = 10
# Starting guess of how many copied tokens P accepts, by match length bucket (3, 4-5, 6-8, 9-15, 16+). Every round of a
# skip arm updates it from the text that P then writes, whether or not the round was skipped.
PRIOR = {"local": (1.7, 2., 2.5, 3., 6.), "store": (.3, .5, 1., 2.5, 6.)}


@dataclass(frozen=True)
class Placement:
    q: bool
    p: bool
    skip: bool = False
    nodes: int = 8       # side nodes for P, the same in every arm of a comparison
    kappa: float = 1.    # skip when expected tokens per ms of the copy >= kappa * the arm's rate with Q


ARMS = {"00": Placement(False, False), "10": Placement(True, False), "01": Placement(False, True),
        "11": Placement(True, True), "S01": Placement(False, True, skip=True), "S11": Placement(True, True, skip=True)}


def bucket(n):
    return sum(n >= edge for edge in (4, 6, 9, 16))


class CopyIndex:
    """Longest-match lookup over token streams: the continuation of the longest (then latest) earlier occurrence."""

    def __init__(self):
        self.stream, self.ends = [], defaultdict(list)

    def extend(self, tokens, new=False):
        if new:
            self.stream.append(-1)
        for token in tokens:
            self.stream.append(token)
            end = len(self.stream)
            if end >= KEY and -1 not in (key := tuple(self.stream[end-KEY:end])):
                self.ends[key].append(end)

    def find(self, tail):
        """tail: the latest committed tokens. Returns (match length, continuation) or None."""
        best, stream = None, self.stream
        for end in reversed(self.ends.get(tuple(tail[-KEY:]), ())[-RECENT:]):
            if end >= len(stream) or stream[end] == -1:
                continue
            n = KEY
            while n < min(COPY, len(tail), end) and stream[end-n-1] == tail[-n-1]:
                n += 1
            if best is None or n > best[0]:
                best = n, end
                if n >= min(COPY, len(tail)):
                    break
        if best is None:
            return None
        text = stream[best[1]:best[1]+COPY]
        return best[0], tuple(text[:text.index(-1)] if -1 in text else text)


class ArmState:
    """What an arm carries from one prompt to the next: the stop rule and, for skip arms, the copy statistics."""

    def __init__(self, handoff=None, copies=None):
        self.handoff = Handoff(mode="cost") if handoff is None else Handoff().load(handoff)
        self.copies = copies or {f"{kind}{b}": [PRIOR_WEIGHT * v, PRIOR_WEIGHT]
                                 for kind, values in PRIOR.items() for b, v in enumerate(values)}

    def dump(self):
        return dict(handoff=self.handoff.state(), copies=self.copies)

    def expected(self, key):
        total, n = self.copies[key]
        return total / n

    def learn(self, key, agreed):
        self.copies[key][0] += agreed
        self.copies[key][1] += 1


def side_nodes(prefix, draft, hazards, sources, budget, eos, limit):
    """Up to `budget` retrieved nodes hanging off the main draft for P. A node at draft position j starts with the
    probability that the draft survives to j and fails there (hazards, from the stop rule); past the end of the draft it
    starts with the survival probability. Below that the best-first order and decay are those of Q's tree."""
    if not budget:
        return set()
    tail, heap, chosen, survival = tuple(prefix[-8:]), [], set(), 1.

    def expand(path, mass, exclude=None):
        weights = edge_weights((tail + path)[-8:], sources, SETTINGS)
        weights.pop(exclude, None)
        total = weights.total()
        for token, weight in weights.most_common(SETTINGS.children):
            heappush(heap, (-mass * weight / total, path + (token,)))

    for j in range(min(len(draft), limit-1) + 1):
        if j and draft[j-1] in eos:
            break
        if j < len(draft):
            expand(draft[:j], survival * hazards[j], exclude=draft[j])
            survival *= 1 - hazards[j]
        else:
            expand(draft, survival)
    while heap and len(chosen) < budget:
        neg, path = heappop(heap)
        chosen.add(path)
        if path[-1] not in eos and len(path) < limit:
            expand(path, -neg * .85)
    return chosen


def run(q, p, prompt, banks, copies, eos, limit, cfg, tested, state):
    """banks: {True: store index with the source under test, False: without it} when `tested` is "store"; for "prompt"
    both entries are the full store and the prompt index is what is switched. copies: static CopyIndex over the store
    texts (skip arms only)."""
    assert tested in ("store", "prompt")
    policy, handoff = TreePolicy(SETTINGS), state.handoff
    sync()
    start = perf_counter()
    prefix = tuple(prompt)
    histories = {}
    for flag in {cfg.q, cfg.p} if tested == "prompt" else {True}:
        histories[flag] = Index()
        if flag:
            histories[flag].append((), prefix)
    see = (lambda flag: (histories[flag], banks[flag])) if tested == "prompt" else (lambda flag: (histories[True], banks[flag]))
    recent, local, waiting = deque(maxlen=4), None, []
    if cfg.skip:
        local = CopyIndex()
        local.extend(prefix)
    cache = q.model(ids_tensor(q, prefix[:-1]), use_cache=True).past_key_values
    verifier = LiveTarget(p, list(prefix))
    sync()
    tick = perf_counter()
    counts, rounds = Counter(prefill_ms=(tick-start)*1000), []

    def settle(final=False):
        """Score every earlier lookup whose continuation P has now written past."""
        for item in list(waiting):
            begin, key, text = item
            written = prefix[begin:begin+len(text)]
            agreed = longest_prefix(text, written)
            if agreed < len(written) or len(written) == len(text) or (final and prefix[-1] in eos):
                state.learn(key, agreed)
                waiting.remove(item)

    while len(prefix) - len(prompt) < limit and prefix[-1] not in eos:
        offset = len(prefix) - len(prompt)
        remaining = limit - offset
        suffixes = [(index, 1.5*.75**age) for age, index in enumerate(reversed(recent))]
        q_sources, p_sources = ([(history, 1.), (bank, .75)] + suffixes
                                for history, bank in (see(cfg.q), see(cfg.p)))
        copied = None
        if cfg.skip:
            stamp = perf_counter()
            tail = prefix[-COPY:]
            options = []
            for kind, index in (("local", local), ("store", copies)):
                found = index.find(tail)
                if found and found[1]:
                    key = f"{kind}{bucket(found[0])}"
                    options.append((state.expected(key), key, found[1]))
                    waiting.append((len(prefix), key, found[1]))
            if options:
                expected, key, text = max(options)
                if (expected + 1) / handoff.p_ms >= cfg.kappa * handoff.rate:
                    text = text[:min(remaining, max(4, ceil(2*expected) + 2))]
                    stop = next((i for i, token in enumerate(text, 1) if token in eos), len(text))
                    copied = text[:stop]
            counts["copy_ms"] += (perf_counter() - stamp) * 1000
        packets = counts["draft_forwards"]
        if copied is None:
            draft, extra, _, commit = draft_round(q, cache, prefix, min(DRAFT, remaining), eos, q_sources, "", "fuse",
                                                  policy, counts, handoff, width=WIDTH)
            assert not extra
            hazards = [handoff.hazard(x) for x in handoff.features]
        else:
            draft, commit = copied, None
            hazards = [1 / (expected + 1)] * len(draft)
        stamp = perf_counter()
        branches = side_nodes(prefix, draft, hazards, p_sources, cfg.nodes, eos, remaining)
        counts["p_build_ms"] += (perf_counter() - stamp) * 1000
        sync()
        drafted = perf_counter()
        emitted, accepted = verify(verifier, draft, branches, eos, remaining, counts)
        sync()
        verified = perf_counter()
        common = longest_prefix(draft, emitted)
        if commit is not None:
            commit(emitted, common)
            handoff.observe_round(common, len(draft), len(emitted), (verified-tick)*1000, (verified-drafted)*1000)
            if common < min(len(draft), len(emitted)):
                rest = draft[common+1:]
                rest = rest[:next((i for i, token in enumerate(rest) if token in eos), len(rest))]
                if rest:
                    index = Index()
                    index.append((prefix + draft[:common+1])[-4:], rest)
                    recent.append(index)
        else:
            handoff.p_ms = .9 * handoff.p_ms + .1 * (verified-drafted) * 1000
        for history in histories.values():
            history.append(prefix[-4:], emitted)
        prefix += emitted
        if cfg.skip:
            local.extend(emitted)
            settle()
        assert verifier.cache.get_seq_length() + len(verifier.pending) == len(prefix)
        assert cache.get_seq_length() < len(prefix)
        counts.update(rounds=1, accepted=accepted, main_accepted=common, draft_tokens=len(draft),
                      skipped_rounds=copied is not None, skipped_tokens=len(emitted) if copied is not None else 0,
                      verifier_branch_nodes=len(branches), p_branch_wins=accepted > common,
                      p_branch_extra_committed=max(0, len(emitted)-common-1) if accepted > common else 0,
                      draft_ms=(drafted-tick)*1000, verify_ms=(verified-drafted)*1000)
        rounds.append(dict(offset=offset, draft=draft, emitted=emitted, accepted=accepted, main_accepted=common,
                           branches=sorted(branches), q_packets=counts["draft_forwards"]-packets,
                           skipped=copied is not None))
        tick = perf_counter()
        counts["maintenance_ms"] += (tick-verified)*1000
    if cfg.skip:
        settle(final=True)
    sync()
    counts["wall_ms"] = (perf_counter()-start)*1000
    return dict(tokens=list(prefix[len(prompt):]), counts=dict(counts), rounds=rounds)
