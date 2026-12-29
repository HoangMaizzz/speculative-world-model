"""Run live retrieval packets and bounded verifier branches with causal KV."""

from collections import Counter, defaultdict, deque
from dataclasses import dataclass, replace
from heapq import heappop, heappush
import math
from time import perf_counter

import torch

from consensus_tree_core import run as original_run, sync
from retrieval_alignment_core import Index, LiveTarget, ids_tensor, longest_prefix
from retrieval_tree_policy import ARMS as TREE_ARMS, TreePolicy

BASE = "w32_backoff"
WIDTH, DRAFT, EXTRA = 32, 16, 8
DECAY = .76
# Logistic hazard of the first P rejection at a drafted token, from Q's own top-8 log-probabilities:
# (intercept, log p(drafted token), top-1 minus top-2 log-prob margin, entropy over the top 8).
# Fitted on the 100-prompt W32 + Soft Backoff trace (AUC 0.95); that trace is disjoint from the
# offset-50 prompts of the presets below. Runs keep adapting it online from P's verdicts.
HAZARD_PRIOR = (-1.1241, -0.1438, -0.9046, 1.0231)
# Margin-only fit on the same disjoint W32 trace, for a confidence ablation.
MARGIN_PRIOR = (0.18505821, 0., -1.21619561, 0.)
# Cost priors (ms per Q packet, ms per P call, tokens per Q packet, committed tokens per ms) from the
# T4x2 W32 benchmark; each run replaces them with online measurements.
COST_PRIOR = (33.3, 89.4, 2.6, 10.6 / (6 * 33.3 + 89.4))
# "token": the draft ends at its first token with S < TOKEN_TAU, S from the frozen hazard prior. Q's greedy chain alone decides, so
# every retrieval policy drafts the same tokens after the same text (the other rules look only when a packet ends, and the policy
# decides where packets end). Chosen on the 200 math prompts: experiments/mimir_scenario6.
TOKEN_TAU = .6


@dataclass(frozen=True)
class Arm:
    feedback: str = ""
    routing: str = ""
    stop: str = ""        # "cost" or "margin": compare one more Q packet with its expected yield;
                          # "fixedcost": the same rule with the cost terms frozen at COST_PRIOR (no timing enters)
    lane_tree: int = 0    # retrieval nodes grown under each shadow lane inside the same Q packet
    lane_within_width: bool = False
    draft_limit: int = DRAFT
    stop_tau: float = .5  # "static": stop when S < tau (frozen hazard); "qconf": stop when prod p_top1 < tau
    width: int = WIDTH    # retrieval nodes packed into one Q forward (main tree + hedge lanes)
    chain: bool = False   # one candidate per node (children = root_children = 1): a Staged-SD-style draft chain
    sources: str = "all"  # "all": request history + corpus + rejected suffixes; "store": the corpus index alone
    fake: tuple = ()      # (m, alpha): m wrong candidates of weight alpha * top hit added at every lookup
    drop: str = ""        # memory sources left out: "H" request history, "R" rejected suffixes (leave-one-out)
    rank: str = ""        # "bucket": self-calibrating tree ranking learned from Q's own greedy tokens (rank_calibration)


ARMS = {
    BASE: Arm(),
    "q_history": Arm("greedy"),
    "p_history": Arm("verified"),
    "p_correction": Arm("correction"),
    "q_p_correction": Arm("mixed"),
    "q_top4": Arm("top4"),
    "fuse_only": Arm(routing="fuse"),
    "roots": Arm(routing="roots"),
    "reuse": Arm(routing="reuse"),
    "fixed2": Arm(routing="fixed2"),
    "budgeted": Arm(routing="budgeted"),
    "top4_budgeted": Arm("top4", "budgeted"),
    "fuse_stop": Arm(routing="fuse", stop="cost"),
    "top4_budgeted_stop": Arm("top4", "budgeted", stop="cost"),
    "top4_budgeted_rlane": Arm("top4", "budgeted", lane_tree=8),
    "call_bound": Arm("top4", "budgeted", stop="cost", lane_tree=8),
    "top4_budgeted_draft8": Arm("top4", "budgeted", draft_limit=8),
    "top4_budgeted_draft12": Arm("top4", "budgeted", draft_limit=12),
    "top4_budgeted_margin": Arm("top4", "budgeted", stop="margin"),
    "top4_budgeted_rlane_w32": Arm("top4", "budgeted", lane_tree=8, lane_within_width=True),
    # Full 200-prompt evaluation: stop-rule baselines and the clean hedging method (no top-4, no budgeting).
    "fuse_len8": Arm(routing="fuse", draft_limit=8),
    "fuse_static": Arm(routing="fuse", stop="static", stop_tau=.55),
    "fuse_qconf": Arm(routing="fuse", stop="qconf", stop_tau=.5),
    "roots_stop": Arm(routing="roots", stop="cost"),
    "fixed2_stop": Arm(routing="fixed2", stop="cost"),
    # Extension 1 (P87-P90): the cost rule with ms per Q packet and committed tokens per ms frozen at the T4 priors, so
    # every decision depends on Q's outputs and P's verdicts only. The whole decode is then a function of Q and the
    # output text, and can be replayed exactly without P (benchmark_full_eval.py --replay-of).
    "fixed2_fcost": Arm(routing="fixed2", stop="fixedcost"),
    "fixed2_qconf": Arm(routing="fixed2", stop="qconf", stop_tau=.5),
    "fuse_adaedl": Arm(routing="fuse", stop="adaedl"),
    # Width check of the placement suite: the method with 64 nodes per Q forward instead of 32.
    "fixed2_stop_w64": Arm(routing="fixed2", stop="cost", width=64),
    # Review round 2 (docs/MEMORY_E2E_PREDICTIONS.vi.md, P34-P42): Staged-SD-style chain and static store against
    # the in-drafter tree with all sources, and the candidate-competition intervention on the GPU.
    "chain": Arm(routing="fuse", chain=True),
    "chain_store": Arm(routing="fuse", chain=True, sources="store"),
    "fuse_store": Arm(routing="fuse", sources="store"),
    "fuse_fake": Arm(routing="fuse", fake=(3, 1.)),
    # Round 3 (docs/MEMORY_E2E_PREDICTIONS.vi.md, P58-P64): the method with the self-calibrating tree ranking, and the
    # method without one memory source at a time (the store and cross-request outputs are left out through the bank).
    "fixed2_rank": Arm(routing="fixed2", stop="cost", rank="bucket"),
    "fixed2_noH": Arm(routing="fixed2", stop="cost", drop="H"),
    "fixed2_noR": Arm(routing="fixed2", stop="cost", drop="R"),
    # Follow-up (P65): the same 3 fake candidates per lookup at weight 0 (placebo: lookup and insertion work, tree
    # unchanged) and at half the top hit's weight.
    "fuse_fake0": Arm(routing="fuse", fake=(3, 0.)),
    "fuse_fakeh": Arm(routing="fuse", fake=(3, .5)),
}
# Self-calibrating rankers, one per arm, kept across prompts like HANDOFF (saved with the run state).
RANKERS = {}
# Token ids used for fake candidates; real ids of the model's vocabulary that Q almost never picks.
FAKE_RANGE = (1000, 61000)


def fake_token(key, j, vocab=None):
    """A deterministic wrong candidate for lookup key `key` (FNV-1a over the key, then slot j), inside FAKE_RANGE
    and, for a small vocabulary, inside its upper half."""
    x = 2166136261
    for t in tuple(key) + (j + 7,):
        x = ((x ^ (int(t) + 1)) * 16777619) % 2**32
    low, high = FAKE_RANGE
    if vocab is not None and high > vocab - 1:
        low, high = min(low, (vocab - 1) // 2), vocab - 1
    return low + x % (high - low)


class FakeCompetitors:
    """An index whose every non-empty hit list gains m wrong candidates, each weighted alpha times the top hit.
    The fakes compete for tree slots and probability mass but are never Q's greedy token, so outputs and drafts
    do not change; only the number of Q packets can. Backoff lookups (key_hits) read the plain table."""

    def __init__(self, index, m, alpha, vocab=None):
        self.index, self.m, self.alpha, self.vocab = index, m, alpha, vocab
        self.table, self.cache = index.table, index.cache

    def hits(self, key):
        n, found = self.index.hits(key)
        if not found:
            return n, found
        top = found[0][1]
        return n, list(found) + [(fake_token(key, j, self.vocab), self.alpha * top) for j in range(self.m)]
# When True, every round of an arm with a stop rule also records the hazard features (log p of the drafted token,
# top-1 minus top-2 log-prob, top-8 entropy) of each drafted token, so the stop decisions can be replayed offline.
LOG_HAZARD = False
DEFAULT = tuple(ARMS)
BUDGET_PRESET = (BASE, "fuse_only", "roots", "fixed2", "budgeted", "q_top4", "top4_budgeted")
CALL_BOUND_PRESET = (BASE, "fuse_only", "fuse_stop", "top4_budgeted", "top4_budgeted_stop",
                     "top4_budgeted_rlane", "call_bound", "top4_budgeted_draft8",
                     "top4_budgeted_draft12", "top4_budgeted_margin", "top4_budgeted_rlane_w32")


# AdaEDL settings from the paper (gamma, beta1, beta2, eps, alpha); the paper gives no initial lambda.
ADAEDL = dict(gamma=.2, beta1=.5, beta2=.9, eps=.01, alpha=.9, lam0=.5)


class Handoff:
    """Cost-aware handoff from Q to P.

    After each Q packet the drafted prefix survives P with probability S = prod(1 - h_t). One more
    packet adds about S * ybar useful tokens and costs one Q packet, while the run as a whole earns
    `rate` committed tokens per ms. Drafting continues while S * ybar >= rate * q_ms. Every quantity
    is measured online; the hazard weights start from HAZARD_PRIOR and take one SGD step per verified
    token. The state lives for the whole process so later prompts start from calibrated values."""

    def __init__(self, lr=.02, mode="cost", tau=.5):
        self.mode = mode
        self.tau = TOKEN_TAU if mode == "token" else tau
        self.w = list(MARGIN_PRIOR if mode == "margin" else HAZARD_PRIOR)
        self.q_ms, self.p_ms, self.ybar, self.rate = COST_PRIOR
        self.lr = lr
        self.features = []
        self.survival = 1.
        # AdaEDL (Agrawal et al. 2024): stop when 1 - sqrt(gamma * H) < lam, lam adapted after verify
        self.lam, self.ar, self.triggered = ADAEDL["lam0"], ADAEDL["alpha"], False

    def state(self):
        return dict(w=list(self.w), q_ms=self.q_ms, p_ms=self.p_ms, ybar=self.ybar, rate=self.rate,
                    mode=self.mode, tau=self.tau, lam=self.lam, ar=self.ar)

    def load(self, state):
        self.mode = state.get("mode", "cost")
        self.tau = state.get("tau", .5)
        self.w = list(state["w"])
        self.q_ms, self.p_ms, self.ybar, self.rate = (state[k] for k in ("q_ms", "p_ms", "ybar", "rate"))
        self.lam, self.ar = state.get("lam", ADAEDL["lam0"]), state.get("ar", ADAEDL["alpha"])
        return self

    @staticmethod
    def features_of(token, ids, logprobs):
        lp = logprobs[ids.index(token)] if token in ids else logprobs[-1]
        entropy = -sum(math.exp(v) * v for v in logprobs)
        return (lp, logprobs[0] - logprobs[1], entropy)

    def hazard(self, x):
        if self.mode == "qconf":                 # training-free confidence of Q: 1 - p(drafted token)
            return 1 - math.exp(min(0., x[0]))
        z = self.w[0] + sum(w * v for w, v in zip(self.w[1:], x, strict=True))
        return 1 / (1 + math.exp(-max(-30., min(30., z))))

    def start_round(self):
        self.features, self.survival, self.triggered = [], 1., False

    def add_token(self, x):
        self.features.append(x)
        self.survival *= 1 - self.hazard(x)
        if self.mode == "adaedl" and 1 - math.sqrt(ADAEDL["gamma"] * max(x[2], 0.)) < self.lam:
            self.triggered = True

    def keep_drafting(self):
        if self.mode == "adaedl":                # checked after each Q packet (a packet may add several tokens)
            return not self.triggered
        if self.mode in ("static", "qconf", "token"):     # fixed-threshold baselines (SpecDec++ / confidence style)
            return self.survival >= self.tau
        return self.survival * self.ybar >= self.rate * self.q_ms

    def observe_packet(self, ms, produced):
        if self.mode != "fixedcost":
            self.q_ms = .9 * self.q_ms + .1 * ms
        self.ybar = .97 * self.ybar + .03 * produced

    def observe_round(self, common, drafted, emitted, round_ms, verify_ms):
        if self.mode == "adaedl":                # Algorithm 1 of AdaEDL
            c = ADAEDL
            self.ar = c["beta1"] * self.ar + (1 - c["beta1"]) * min(common, drafted) / max(drafted, 1)
            if self.ar < c["alpha"]:
                target = self.lam + c["eps"]
            elif min(common, drafted) != DRAFT:
                target = self.lam - c["eps"]
            else:
                target = self.lam
            self.lam = c["beta2"] * self.lam + (1 - c["beta2"]) * target
        frozen = self.mode in ("static", "qconf", "adaedl", "token")
        for t, x in enumerate([] if frozen else self.features[:drafted]):
            if t > common:
                break
            label = 1. if t == common and common < min(drafted, emitted) else 0.
            if t == common and not label:
                break
            g = label - self.hazard(x)
            self.w[0] += self.lr * g
            for i, v in enumerate(x, 1):
                if self.mode != "margin" or i == 2:
                    self.w[i] += self.lr * g * v
        if self.mode == "fixedcost":           # cost terms stay at the priors: no wall-clock time enters a decision
            return
        self.p_ms = .9 * self.p_ms + .1 * verify_ms
        self.rate = .95 * self.rate + .05 * emitted / max(round_ms, 1e-3)


HANDOFF = {}


class Feedback:
    def __init__(self, mode):
        self.mode = mode
        self.primary = Index()
        self.correction = Index()

    def sources(self):
        items = [(self.primary, 1.5)] if self.mode else []
        if self.mode == "mixed":
            items.append((self.correction, 1.5))
        return items

    def observe(self, prefix, draft, emitted, common, rows, eos):
        if self.mode in ("greedy", "mixed"):
            self.primary.append(prefix[-4:], draft)
        if self.mode == "verified":
            self.primary.append(prefix[-4:], emitted)
        if self.mode in ("correction", "mixed") and common < min(len(draft), len(emitted)):
            token = emitted[common]
            if token not in eos:
                index = self.primary if self.mode == "correction" else self.correction
                index.append((prefix + draft[:common])[-4:], (token,))
        if self.mode != "top4":
            return
        for position, probabilities in enumerate(rows):
            key = (prefix + draft[:position])[-4:]
            for token, probability in list(probabilities.items())[:4]:
                count = max(1, round(probability * 10))
                for length in range(1, len(key) + 1):
                    short = key[-length:]
                    self.primary.table[short][token] += count
                    self.primary.cache.pop(short, None)


def compact(cache, base, rows):
    if rows != list(range(len(rows))):
        indices = {}
        for entries in (cache.key_cache, cache.value_cache):
            for layer in entries:
                if layer.device not in indices:
                    indices[layer.device] = torch.tensor([base + j for j in rows], device=layer.device)
                layer[..., base:base + len(rows), :].copy_(layer.index_select(2, indices[layer.device]))
    cache.crop(base + len(rows))


def packed(model, cache, physical_base, tokens, positions, ancestors, linear=False, hidden=False):
    kwargs = {}
    if not linear:
        mask = torch.full((len(tokens), cache.get_seq_length() + len(tokens)),
                          torch.finfo(model.dtype).min, dtype=model.dtype)
        mask[:, :physical_base] = 0
        for row, parents in enumerate(ancestors):
            mask[row, [physical_base + j for j in parents]] = 0
        kwargs = dict(attention_mask=mask[None, None].to(model.device),
                      position_ids=ids_tensor(model, positions))
    out = model(ids_tensor(model, tokens), past_key_values=cache, use_cache=True,
                output_hidden_states=hidden, **kwargs)
    if hidden:
        return out.logits[0], out.hidden_states[-1][0]
    return out.logits[0]


def verify(verifier, draft, branches, eos, remaining, counts):
    if not branches:
        result = verifier.verify(list(draft), eos, remaining)
        tokens = tuple(result["committed_tokens"])
        return tokens, min(len(tokens), result["accepted_draft"])
    branch_order = sorted(branches, key=lambda p: (len(p), p))
    order = [draft[:length] for length in range(1, len(draft) + 1)] + branch_order
    pending = tuple(verifier.pending)
    base = verifier.cache.get_seq_length()
    indices = {path: len(pending) + i for i, path in enumerate(order)}
    ancestors = [list(range(i + 1)) for i in range(len(pending))]
    positions = list(range(base, base + len(pending)))
    for path in order:
        ancestors.append(list(range(len(pending))) + [indices[path[:i]] for i in range(1, len(path) + 1)])
        positions.append(base + len(pending) + len(path) - 1)
    logits = packed(verifier.model, verifier.cache, base,
                    pending + tuple(path[-1] for path in order), positions, ancestors)
    predicted = logits.argmax(-1).tolist()
    keep = list(range(len(pending)))
    path = ()
    row = len(pending) - 1
    while len(path) < remaining:
        token = predicted[row] if row >= 0 else verifier.next_token
        path += (token,)
        if path not in indices:
            break
        row = indices[path]
        keep.append(row)
        if token in eos:
            break
    compact(verifier.cache, base, keep)
    accepted = len(keep) - len(pending)
    verifier.pending = list(path[accepted:])
    counts["p_tree_calls"] += 1
    return path, accepted


def oracle_verify(reference, offset, draft, branches, eos, remaining, counts):
    """What `verify` returns when P's greedy token at every node it reaches is the next token of `reference` (the
    output text from `offset` on). Same walk as the tree path: follow the reference while the path is in the tree,
    stop after the first token outside it or at EOS; the chain path (no branches) gives the same result as decide()."""
    indices = {draft[:i] for i in range(1, len(draft) + 1)} | set(branches)
    path = ()
    while len(path) < remaining:
        token = reference[offset + len(path)]
        path += (token,)
        if path not in indices or token in eos:
            break
    accepted = len(path) if path in indices else len(path) - 1
    if branches:
        counts["p_tree_calls"] += 1
    return path, accepted


def shortlist(alternatives, continuations, eos):
    offers = [(value * DECAY**depth, position, token, depth)
              for value, position, token in sorted(alternatives, reverse=True)[:EXTRA]
              for depth, next_token in enumerate(continuations[position, token])
              if next_token not in eos]
    return sorted(offers, reverse=True)[:EXTRA]


def select_lanes(alternatives, continuations, horizon, eos, budgeted):
    # Only alternatives from earlier packets are visible here.
    ranked = sorted(alternatives, reverse=True)
    if budgeted:
        ranked = ranked[:EXTRA]
    offers = [(value * DECAY**(len(continuations[j, token]) - int(not budgeted)),
               j, token) for value, j, token in ranked
              if j + len(continuations[j, token]) < horizon
              and continuations[j, token][-1] not in eos]
    offers = sorted(offers, reverse=True)[:2]
    if budgeted and offers:
        scores = [v for v, *_ in shortlist(alternatives, continuations, eos)]
        scores = sorted(scores + [v for v, *_ in offers], reverse=True)
        cutoff = scores[min(EXTRA, len(scores)) - 1]
        offers = [offer for offer in offers if offer[0] >= cutoff]
    return offers


def reuse_branches(draft, alternatives, known, horizon, eos):
    queue = []
    for score, position, token in alternatives:
        path = draft[:position] + (token,)
        heappush(queue, (-score * (1.35 if path in known else 1), path))
    chosen = set()
    while queue and len(chosen) < EXTRA:
        score, path = heappop(queue)
        if path in chosen:
            continue
        chosen.add(path)
        if len(path) >= horizon:
            continue
        if path in known:
            token, decay = known[path], DECAY
        elif len(path) < len(draft):
            token, decay = draft[len(path)], .38
        else:
            continue
        if token not in eos:
            heappush(queue, (score * decay, path + (token,)))
    return chosen


def draft_round(q, cache, prefix, horizon, eos, sources, feedback, mode, policy, counts,
                handoff=None, lane_policy=None, states=None, lane_within_width=False, width=WIDTH, roots=None):
    """`roots`: optional list that receives what mimir_engine.target_nodes grows from: (probability, draft position, tokens known to follow)
    of every runner-up token, then of the whole draft."""
    base = cache.get_seq_length()
    trunk = prefix[base:]
    assert trunk
    anchors = list(range(len(trunk)))
    main = []
    draft = ()
    known = {}
    alternatives = []
    continuations = {}
    lane_rows = defaultdict(list)
    probabilities = []
    survival = 1.
    delayed = mode in ("fixed2", "budgeted")
    need_prob = (feedback == "top4" or mode in ("roots", "reuse", "fixed2", "budgeted")
                 or handoff is not None)
    if handoff is not None:
        handoff.start_round()

    while len(draft) < horizon and (not draft or draft[-1] not in eos):
        construction = perf_counter()
        start = len(draft)
        if not delayed and start:
            base = cache.get_seq_length()
            trunk = draft[-1:]
            anchors = [0]
            main = []
        offset = cache.get_seq_length() - base
        ranked = policy.build((prefix + draft)[-8:], sources, horizon - start - 1,
                              len(prefix) + start - 1, counts)
        lanes = select_lanes(alternatives, continuations, horizon, eos, mode == "budgeted") if delayed else []
        subtrees = []
        if lane_policy is not None:
            for _, j, token in lanes:
                cont = continuations[j, token]
                depth = horizon - j - len(cont)
                subtrees.append(lane_policy.build((prefix + draft[:j] + cont)[-8:], sources, depth,
                                                 len(prefix) + j + len(cont) - 1, Counter()))
        lane_nodes = sum(map(len, subtrees))
        main_budget = width - len(lanes) - (lane_nodes if lane_within_width else 0)
        assert main_budget >= 0
        paths = sorted(ranked[:main_budget], key=lambda p: (len(p), p))
        root = draft[-1:] if delayed and start else trunk
        first = len(root)
        locations = {path: first + i for i, path in enumerate(paths)}
        tokens = root + tuple(p[-1] for p in paths)
        tokens += tuple(continuations[j, token][-1] for _, j, token in lanes)
        if delayed and start:
            ancestors = [anchors + main + [offset]]
            positions = [len(prefix) + start - 1]
            main.append(offset)
        else:
            ancestors = [list(range(i + 1)) for i in range(first)]
            positions = list(range(base, base + first))
        for path in paths:
            ancestors.append(anchors + main + [offset + locations[path[:i]] for i in range(1, len(path) + 1)])
            positions.append(len(prefix) + start + len(path) - 1)
        for i, (_, j, token) in enumerate(lanes, first + len(paths)):
            prior = lane_rows[j, token]
            ancestors.append(anchors + main[:j] + prior + [offset + i])
            positions.append(len(prefix) + j + len(prior))
        # Retrieval-accelerated lanes: under each lane's newest token, pack a small retrieval subtree
        # so one Q packet can extend the lane by several Q-greedy tokens instead of one.
        sub_locations = []
        if subtrees:
            extra = []
            row = first + len(paths) + len(lanes)
            for i, (_, j, token) in enumerate(lanes):
                lane_row = first + len(paths) + i
                prior = lane_rows[j, token]
                local = {}
                for path in sorted(subtrees[i], key=lambda p: (len(p), p)):
                    local[path] = row
                    row += 1
                    extra.append(path[-1])
                    ancestors.append(anchors + main[:j] + prior + [offset + lane_row] +
                                     [offset + local[path[:i]] for i in range(1, len(path) + 1)])
                    positions.append(len(prefix) + j + len(prior) + len(path))
                sub_locations.append(local)
            tokens += tuple(extra)
            counts["lane_tree_nodes"] += len(extra)
        counts["q_build_ms"] += (perf_counter() - construction)*1000
        logits = packed(q, cache, base, tokens, positions, ancestors,
                        linear=not paths and not lanes and offset == 0, hidden=states is not None)
        if states is not None:
            logits, hidden_rows = logits
        top1 = logits.argmax(-1).tolist()
        for lane, (i, (_, j, token)) in enumerate(enumerate(lanes, first + len(paths))):
            lane_rows[j, token].append(offset + i)
            continuations[j, token] += (top1[i],)
            if not sub_locations:
                continue
            local, walk = sub_locations[lane], (top1[i],)
            while (walk in local and continuations[j, token][-1] not in eos
                   and j + len(continuations[j, token]) < horizon):
                r = local[walk]
                lane_rows[j, token].append(offset + r)
                continuations[j, token] += (top1[r],)
                walk += (top1[r],)
                counts["lane_tree_hits"] += 1
        path = ()
        used = []
        keep = anchors.copy()
        row = first - 1
        while len(draft) < horizon:
            used.append(row)
            token = top1[row]
            draft += (token,)
            path += (token,)
            if token in eos or len(draft) == horizon or path not in locations:
                break
            row = locations[path]
            main.append(offset + row)
            keep.append(row)
        if states is not None:
            # Final hidden state of every row that produced a draft token, in draft order.
            states.append(hidden_rows[used].to(torch.float16).cpu())
        if need_prob:
            raw = logits[used].float()
            values, ids = raw.topk(EXTRA if mode or handoff is not None else 4, dim=-1)
            logprobs = values - raw.logsumexp(dim=-1, keepdim=True)
            probs = logprobs.exp().tolist()
            ids, logprobs = ids.tolist(), logprobs.tolist()
            if handoff is not None:
                for n, (row_ids, row_lps) in enumerate(zip(ids, logprobs, strict=True), 1):
                    handoff.add_token(Handoff.features_of(draft[start + n - 1], row_ids, row_lps))
                    if handoff.mode == "reference":
                        handoff.follow(draft[start + n - 1])
                    if handoff.mode in ("token", "reference") and n < len(used) and not handoff.keep_drafting():
                        drop = len(used) - n            # tokens after the stop leave no trace: draft, KV rows, hedge, memory
                        draft, used, keep, main = draft[:-drop], used[:n], keep[:-drop], main[:-drop]
                        ids, probs, logprobs = ids[:n], probs[:n], logprobs[:n]
                        break
        if hasattr(policy, "learn"):
            stamp = perf_counter()
            policy.learn(draft[start:], eos)
            counts["rank_learn_ms"] += (perf_counter() - stamp) * 1000
        if mode == "reuse":
            known.update({draft[:start] + path: top1[row] for path, row in locations.items()})
        if need_prob:
            for j, (row_ids, row_probs) in enumerate(zip(ids, probs, strict=True), start):
                row_prob = dict(zip(row_ids, row_probs, strict=True))
                probabilities.append(row_prob)
                if mode in ("roots", "reuse", "fixed2", "budgeted"):
                    for token, probability in row_prob.items():
                        if token != draft[j] and token not in eos:
                            alternatives.append((survival * probability, j, token))
                            continuations[j, token] = (token,)
                    survival *= max(row_prob.get(draft[j], .01), .01)**.55
        if not delayed:
            compact(cache, base, keep)
        else:
            assert len(main) == len(draft) - 1
        counts.update(draft_forwards=1, tree_nodes=len(paths), shadow_nodes=len(lanes),
                      q_packets_with_shadow=bool(lanes),
                      displaced_nodes=len(ranked)-len(paths), q_used_nodes=len(used)-1,
                      q_zero_hit=bool(paths) and len(used)==1)
        packed_nodes = len(paths) + len(lanes) + lane_nodes
        counts["q_candidate_nodes"] += packed_nodes
        counts["peak_q_candidate_nodes"] = max(counts["peak_q_candidate_nodes"], packed_nodes)
        counts["peak_packet_cache_rows"] = max(counts["peak_packet_cache_rows"],
                                                cache.get_seq_length() - base)
        if handoff is not None:
            handoff.observe_packet((perf_counter() - construction) * 1000, len(used))
            if draft[-1] not in eos and len(draft) < horizon and not handoff.keep_drafting():
                counts["handoff_early"] += 1
                break
    if mode == "reuse":
        branches = reuse_branches(draft, alternatives, known, horizon, eos)
    else:
        branches = {draft[:j] + continuations[j, token][:d+1]
                    for _, j, token, d in shortlist(alternatives, continuations, eos)}
    assert len(branches) <= EXTRA
    assert all(path[:-1] in branches or path[:-1] == draft[:len(path)-1] for path in branches)

    if roots is not None:
        roots += [(value, j, continuations[j, token]) for value, j, token in alternatives] + [(survival, len(draft), ())]

    def commit(emitted, common):
        need = len(prefix) + len(emitted) - 1
        if not delayed:
            cache.crop(min(cache.get_seq_length(), len(prefix) + common, need))
            return
        keep = anchors + main[:min(common, len(emitted)-1)]
        if common < min(len(draft), len(emitted)-1):
            key = common, emitted[common]
            take = min(longest_prefix(continuations.get(key, ()), emitted[common:]),
                       len(emitted)-common-1, len(lane_rows[key]))
            keep += lane_rows[key][:take]
            counts["reused_shadow_kv"] += take
        compact(cache, base, keep)
        assert cache.get_seq_length() <= need
    return draft, branches, probabilities, commit


def run(q, p, prompt, corpus, eos, limit, name, state_log=None, oracle=None):
    """state_log: optional list; when given, each round appends the drafter's final hidden states
    (one fp16 row per draft token) so the state-keyed lookahead memory can be replayed offline.
    oracle: optional output text (token ids after the prompt). When given, P is never called: each verification is
    `oracle_verify` against this text, so the run needs Q only (p may be None)."""
    cfg = ARMS[name]
    settings = TREE_ARMS[BASE]
    if cfg.width != WIDTH:
        settings = replace(settings, width=cfg.width)
    if cfg.chain:
        settings = replace(settings, children=1, root_children=1)
    if cfg.rank:
        from rank_calibration import BucketCalibrator, CalibratedPolicy
        policy = CalibratedPolicy(settings, RANKERS.setdefault(name, BucketCalibrator()))
    else:
        policy = TreePolicy(settings)
    if name == BASE:
        assert state_log is None, "state logging needs the frontier drafting path"
        return original_run(q, p, list(prompt), corpus, eos, limit, "base", tree_width=WIDTH, policy=policy)
    sync()
    start = perf_counter()
    prefix = tuple(prompt)
    history = Index()
    recent = deque(maxlen=4)
    feedback = Feedback(cfg.feedback)
    handoff = HANDOFF.setdefault(name, Handoff(mode=cfg.stop, tau=cfg.stop_tau)) if cfg.stop else None
    lane_policy = TreePolicy(replace(TREE_ARMS[BASE], width=cfg.lane_tree)) if cfg.lane_tree else None
    history.append((), prefix)
    cache = q.model(ids_tensor(q, prefix[:-1]), use_cache=True).past_key_values
    verifier = LiveTarget(p, list(prefix)) if oracle is None else None
    sync()
    tick = perf_counter()
    counts = Counter(prefill_ms=(tick-start)*1000)
    rounds = []
    while len(prefix) - len(prompt) < limit and prefix[-1] not in eos:
        offset = len(prefix) - len(prompt)
        remaining = limit - offset
        missing = prefix[cache.get_seq_length():]
        if not cfg.routing and len(missing) > 1:
            q.model(ids_tensor(q, missing[:-1]), past_key_values=cache, use_cache=True)
            counts["q_fill_calls"] += 1
        if cfg.sources == "store":
            sources = [(corpus, .75)]
        else:
            sources = [(history, 1.), (corpus, .75)] if "H" not in cfg.drop else [(corpus, .75)]
            if "R" not in cfg.drop:
                sources.extend((idx, 1.5*.75**age) for age, idx in enumerate(reversed(recent)))
            sources += feedback.sources()
        if cfg.fake:
            sources = [(FakeCompetitors(idx, *cfg.fake, vocab=q.config.vocab_size), w) for idx, w in sources]
        packet_states = [] if state_log is not None else None
        packets_before = counts["draft_forwards"]
        draft, branches, probs, commit = draft_round(q, cache, prefix, min(cfg.draft_limit, remaining), eos,
                                                     sources, cfg.feedback, cfg.routing, policy, counts,
                                                     handoff, lane_policy, packet_states, cfg.lane_within_width,
                                                     cfg.width)
        sync()
        drafted = perf_counter()
        if oracle is None:
            emitted, accepted = verify(verifier, draft, branches, eos, remaining, counts)
        else:
            emitted, accepted = oracle_verify(oracle, offset, draft, branches, eos, remaining, counts)
        sync()
        verified = perf_counter()
        common = longest_prefix(draft, emitted)
        commit(emitted, common)
        if handoff is not None:
            handoff.observe_round(common, len(draft), len(emitted), (verified - tick) * 1000,
                                  (verified - drafted) * 1000)
        counts["draft_tokens"] += len(draft)
        if state_log is not None:
            hidden = torch.cat(packet_states)
            assert hidden.shape[0] == len(draft)
            state_log.append(hidden)
        if common < min(len(draft), len(emitted)):
            suffix = []
            for token in draft[common+1:]:
                if token in eos:
                    break
                suffix.append(token)
            if suffix:
                index = Index()
                index.append((prefix + draft[:common+1])[-4:], suffix)
                recent.append(index)
        stamp = perf_counter()
        feedback.observe(prefix, draft, emitted, common, probs, eos)
        counts["feedback_ms"] += (perf_counter()-stamp)*1000
        history.append(prefix[-4:], emitted)
        prefix += emitted
        assert verifier is None or verifier.cache.get_seq_length() + len(verifier.pending) == len(prefix)
        assert cache.get_seq_length() < len(prefix)
        counts.update(rounds=1, accepted=accepted, main_accepted=common,
                      branch_accepted=max(0, accepted-common), verifier_branch_nodes=len(branches),
                      p_branch_wins=accepted > common,
                      p_branch_extra_committed=max(0, len(emitted)-common-1) if accepted > common else 0,
                      draft_ms=(drafted-tick)*1000, verify_ms=(verified-drafted)*1000)
        rounds.append(dict(offset=offset, draft=draft, emitted=emitted, accepted=accepted,
                           main_accepted=common, branches=sorted(branches),
                           q_packets=counts["draft_forwards"]-packets_before))
        if LOG_HAZARD and handoff is not None:
            rounds[-1]["hazard_x"] = [[round(v, 4) for v in x] for x in handoff.features]
        tick = perf_counter()
        counts["maintenance_ms"] += (tick-verified)*1000
    sync()
    counts["wall_ms"] = (perf_counter()-start)*1000
    return dict(tokens=list(prefix[len(prompt):]), counts=dict(counts), rounds=rounds)
