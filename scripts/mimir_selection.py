"""MimirDraft as a decoder that chooses among ranking policies by replaying its own drafts (scenario 9, script of 28/12/2026).

Every round
  draw       one of K policies, with probability proportional to exp(-gamma * C_k), C_k: drafter calls policy k would have needed so far,
             gamma = 2 sqrt(ln K / ((H - 1)^2 + D)), D: sum over earlier rounds of (largest - smallest V)^2. No parameter to choose.
  draft      with that policy. The draft ends where the reference rule says (`Reference`): never where the drawn policy would have ended it.
  replay     while the target checks the draft on the GPU, one CPU thread counts the calls V_k that each policy needs for this draft.
The sums start at zero when a session starts and are kept across prompts. The policy that drafted has V_k = its own calls, the guide (pi_0)
has the calls counted by the rule, so K - 2 policies are replayed after the draft (K - 1 when the guide drafts).

Scenario 11 (script of 29/12/2026): any list of policies (names of mimir_select.hpp: "kind:sources"), any of them as the guide, one policy
that is its own guide, and with `call_ms` a draw on time instead of calls: C_k sums c0 * (calls without a tree) + c1 * (calls with one),
and H - 1 becomes c1 * H - c0, the widest gap one draft can have.

Reference rule: the guide, the tuned fixed policy, is replayed on the tokens as they are drafted. Where one of its calls ends, the cost rule
is evaluated with frozen costs and the running mean of tokens per call of that replay. If it says stop, later tokens of the packet are
dropped before any memory sees them. Hence the drafts are those of the guide alone, whichever policy is drawn.

Scenario 12 (script of 31/12/2026): with `moving` the guide of a round is the policy with the smallest C_k so far, the first of them in a tie.
It follows from the earlier drafts alone, so the drafts still do not depend on which policy is drawn. `Means` is the rule that goes with it:
a running mean of tokens per call for every policy, since the mean of one guide is wrong for the next.

Scenario 13 (script of 1/1/2027): `price` gives every policy k the time c_k of one of its drafter calls, measured before and then fixed. The
draw adds up c_k V_k, H - 1 becomes H max c - min c (Corollary A.18), and the moving guide is the policy with the smallest such sum. With
`replay_threads` the policies are replayed by several CPU threads; the counts are the same. With `always` (an arm of 2/1/2027) nothing is drawn:
one named policy writes every draft while the guide still ends it, the decoder that selection is compared with under one and the same guide."""

from concurrent.futures import ThreadPoolExecutor
import ctypes as C
import math
from random import Random
from time import perf_counter

import numpy as np

from frontier_e2e_core import COST_PRIOR, DRAFT, Handoff
from mimir_engine import DOUBLE, ints, library, target_nodes

KINDS = ("fixed", "bucket", "tuned", "mimir", "mimirx")       # tuned: the guide
GUIDE = KINDS.index("tuned")
STORE, NOISE_WEIGHT, OLD_DRAFTS = .75, .75, .25              # fixed and bucket: the weights of fixed64 and bucket64_drafts


class Frozen(Handoff):
    """The cost rule at the end of the arm's own drafter calls, with q_ms and rate fixed in advance.
    With `call_ms` = (C_Q, C_P) the rate follows the text instead: after every round 0.95 rate + 0.05 tokens / (C_Q * calls of the guide + C_P),
    from the prior of the running rule. No clock enters it, so it is the same whichever policy drafts."""

    def __init__(self, q_ms, rate=None, call_ms=None):
        super().__init__(mode="fixedcost")
        self.q_ms, self.call_ms, self.packets = q_ms, call_ms, 0
        if rate is not None:
            self.rate = rate
        assert (rate is None) == (call_ms is not None)

    def start_round(self):
        super().start_round()
        self.packets = 0

    def observe_packet(self, ms, produced):
        super().observe_packet(ms, produced)
        self.packets += 1

    def observe_round(self, common, drafted, emitted, round_ms, verify_ms):
        super().observe_round(common, drafted, emitted, round_ms, verify_ms)
        if self.call_ms:
            self.rate = .95 * self.rate + .05 * emitted / (self.call_ms[0] * self.packets + self.call_ms[1])


class Reference(Frozen):
    """The same rule evaluated at the ends of the guide's calls; `engine`: the Selection that replays the guide"""

    def __init__(self, q_ms, rate=None, call_ms=None):
        super().__init__(q_ms, rate, call_ms)
        self.mode, self.engine, self.stopped = "reference", None, False

    def start_round(self):
        super().start_round()
        self.stopped = False

    def follow(self, token):
        produced = self.engine.follow(token)
        if produced:
            self.packets += 1
            self.ybar = .97 * self.ybar + .03 * produced
            self.stopped = self.survival * self.ybar < self.rate * self.q_ms

    def keep_drafting(self):
        return not self.stopped

    def observe_packet(self, ms, produced):
        pass

    def observe_round(self, common, drafted, emitted, round_ms, verify_ms):
        self.mode = "fixedcost"         # hazard weights learn as in the frozen rule, costs do not
        super().observe_round(common, drafted, emitted, round_ms, verify_ms)
        self.mode = "reference"


class Means(Reference):
    """The reference rule with one running mean of tokens per call for each policy (scenario 12). A draft of s tokens that policy k needs V_k
    calls for updates its mean V_k times with s / V_k. While a draft is written the rule starts from the guide's mean and follows the guide's
    calls as before; that temporary value is dropped when the round ends."""

    def __init__(self, q_ms, policies, rate=None, call_ms=None):
        super().__init__(q_ms, rate, call_ms)
        self.ybars = [self.ybar] * policies

    def start_round(self):
        super().start_round()
        self.ybar = self.ybars[self.engine.guide]

    def observe_round(self, common, drafted, emitted, round_ms, verify_ms):
        super().observe_round(common, drafted, emitted, round_ms, verify_ms)
        self.ybars = settled(self.ybars, self.engine.V, drafted)

    def state(self):
        return super().state() | dict(ybars=list(self.ybars))

    def load(self, state):
        super().load(state)
        self.ybars = list(state["ybars"])
        return self


def settled(ybars, V, drafted):
    """the means after a draft of `drafted` tokens"""
    out = []
    for y, v in zip(ybars, V, strict=True):
        for _ in range(v):
            y = .97 * y + .03 * drafted / v
        out.append(y)
    return out


def leader(totals):
    """the moving guide: the policy with the smallest sum so far, the first in a tie (hence the first policy in the first round)"""
    return min(range(len(totals)), key=lambda k: (totals[k], k))


def widest(call_ms=None, prices=()):
    """largest gap between two policies on one draft: H - 1 calls, or in ms when calls without and with a tree take call_ms, or when a call of
    policy k takes prices[k]"""
    if prices:
        return DRAFT * max(prices) - min(prices)
    return call_ms[1] * DRAFT - call_ms[0] if call_ms else DRAFT - 1


def rate_of(K, spread, reach=DRAFT - 1):
    return 2 * math.sqrt(math.log(K) / (reach ** 2 + spread))


def probabilities(totals, spread, reach=DRAFT - 1):
    gamma, low = rate_of(len(totals), spread, reach), min(totals)
    w = [math.exp(-gamma * (c - low)) for c in totals]
    return [x / sum(w) for x in w]


def certain(K, k):
    """the draw of an arm with `always`"""
    return [float(i == k) for i in range(K)]


def bound(K, spread, reach=DRAFT - 1):
    """Most by which sum_t <p_t, V_t> can exceed the calls of the best policy: sqrt(ln K ((H-1)^2 + D)). Derivation: exponential weights with
    a falling rate lose at most ln K / gamma_T + sum gamma_t s_t^2 / 8, s_t the spread of round t; both halves are at most half the root."""
    return math.sqrt(math.log(K) * (reach ** 2 + spread))


def losses(V, E, call_ms=(), prices=()):
    """what the draw adds up per policy: its calls, or their time when calls without a tree (E of the V) take call_ms[0] and the others call_ms[1],
    or when a call of policy k takes prices[k]"""
    if prices:
        return [c * v for c, v in zip(prices, V, strict=True)]
    return [call_ms[0] * e + call_ms[1] * (v - e) for v, e in zip(V, E, strict=True)] if call_ms else list(V)


class Selection:
    """Memory, K policies and the state of the draw; `build` and `learn` are the policy interface of draft_round (the drawn policy)."""

    def __init__(self, cfg, eos, vocab, documents, seed=1, extras=()):
        """`extras`: more sources, one list of texts each, read by the policies whose name holds the digit of its place"""
        self.lib, self.cfg, self.seed = library(), cfg, getattr(cfg, "draw_seed", 0) or seed      # `seed` alone also fixes the useless sources
        self.names = getattr(cfg, "policies", ()) or (KINDS if not cfg.noise else tuple(k + "+" for k in KINDS) + KINDS)
        self.K, self.guide = len(self.names), self.names.index(getattr(cfg, "guide", "") or "tuned")
        self.call_ms, self.moving, self.V = getattr(cfg, "call_ms", ()), getattr(cfg, "moving", False), []
        self.reach, self.prices = widest(self.call_ms), ()
        self.always = self.names.index(cfg.always) if getattr(cfg, "always", "") else None
        self.h = self.lib.ms_new(",".join(self.names).encode(), cfg.width, STORE, cfg.noise, NOISE_WEIGHT, OLD_DRAFTS, cfg.lr, vocab, ints(sorted(eos)), len(eos), self.guide, seed, len(extras))
        self.out, self.len = (C.c_int * (cfg.width * 16))(), (C.c_int * cfg.width)()
        reads = [n.split(":")[1] if ":" in n else "" if n == "none" else "hsrdn" if n[-1] == "+" else "hsrd" for n in self.names]
        self.lib.ms_threads(self.h, getattr(cfg, "replay_threads", 1))
        self.store = any("s" in r for r in reads)       # else neither the store nor finished outputs are kept
        for doc in documents:
            buffer = ints(doc)
            if self.store:
                self.lib.ms_add(self.h, buffer, len(doc))
            if cfg.noise:
                self.lib.ms_add_noise(self.h, buffer, len(doc))
        for k, texts in enumerate(extras):
            for doc in texts if any(str(k) in r for r in reads) else ():
                self.lib.ms_add_extra(self.h, k, ints(doc), len(doc))
        self.totals, self.spread, self.round = [0] * self.K, 0, 0
        self.means = [COST_PRIOR[2]] * self.K       # those of `Means`, rebuilt from the log by `replay`
        self.pool, self.job, self.log = ThreadPoolExecutor(1), None, []

    def __del__(self):
        if getattr(self, "pool", None):
            self.pool.shutdown(wait=True)
        if getattr(self, "h", None):
            self.lib.ms_free(self.h)

    def price(self, ms):
        """from now on (before the first round) the draw and the moving guide count ms[k] for a drafter call of policy k"""
        assert len(ms) == self.K and min(ms) > 0 and not self.call_ms and not self.round
        self.prices, self.reach = tuple(ms), widest(prices=ms)
        return self

    # ---- one request
    def start(self, prompt):
        self.log = []
        self.lib.ms_start(self.h, ints(prompt), len(prompt))

    def draw(self, horizon, handoff):
        self.p, self.first_call = probabilities(self.totals, self.spread, self.reach) if self.always is None else certain(self.K, self.always), len(self.log)
        u, self.k = Random(f"{self.seed}:{self.round}").random(), 0         # one number per round: a resumed session draws the same
        for self.k, x in enumerate(self.p):
            u -= x
            if u < 0:
                break
        self.horizon, self.guide_calls = horizon, 0
        self.choose_guide()
        self.lib.ms_begin(self.h, self.k, horizon)
        handoff.engine = self
        self.known = dict(guide=self.guide, ybar=[round(y, 6) for y in handoff.ybars], rate=handoff.rate) if isinstance(handoff, Means) else {}

    def choose_guide(self):
        """the guide of the coming round; the drawn policy plays no part in it"""
        if self.moving:
            self.guide = leader(self.totals)
            self.lib.ms_set_guide(self.h, self.guide)

    def follow(self, token):
        n = self.lib.ms_follow(self.h, token)
        self.guide_calls += n > 0
        return n

    def build(self, ctx, sources, depth, cache_size, stats):
        n = self.lib.ms_build(self.h, self.k, ints(ctx), len(ctx), depth, self.out, self.len)
        lengths = self.len[:n]
        tokens, at, paths = self.out[:sum(lengths)], 0, []
        for m in lengths:
            paths.append(tuple(tokens[at:at + m]))
            at += m
        self.nodes = n
        return paths

    def learn(self, greedy, eos):
        self.lib.ms_learn(self.h, self.k, ints(greedy), len(greedy))
        self.log.append([len(greedy), self.nodes, 0., 0, []])

    def replay_draft(self, draft, packets):
        calls, empty = (C.c_int * self.K)(*[-1] * self.K), (C.c_int * self.K)()
        calls[self.guide], empty[self.guide] = self.guide_calls, self.lib.ms_guide_empty(self.h)
        calls[self.k], empty[self.k] = packets, sum(not c[1] for c in self.log[self.first_call:])
        if self.K > 1:
            self.job = self.pool.submit(self.lib.ms_replay, self.h, ints(draft), len(draft), self.horizon, calls, empty).result, calls, empty
        else:
            self.job = (lambda: 0.), calls, empty       # nothing left to replay

    def join(self, counts):
        begun = perf_counter()
        job, calls, empty = self.job
        spent, waited = job(), 1000 * (perf_counter() - begun)
        V, E = list(calls), list(empty)
        self.V = V
        row = self.known | dict(policy=self.k, p=[round(x, 6) for x in self.p], V=V, replay_ms=round(spent, 4), wait_ms=round(waited, 4)) | (dict(E=E) if self.call_ms else {})
        self.settle(V, E)
        counts.update(select_replay_ms=spent, select_wait_ms=waited)
        return row

    def settle(self, V, E):
        loss = losses(V, E, self.call_ms, self.prices)
        self.totals = [c + v for c, v in zip(self.totals, loss, strict=True)]
        self.spread += (max(loss) - min(loss)) ** 2
        self.round += 1

    def observe(self, draft, accepted, emitted):
        self.lib.ms_observe(self.h, ints(draft), len(draft), accepted, ints(emitted), len(emitted))

    def target_nodes(self, draft, roots, room):
        return target_nodes(self.lib.ms_target, self.h, draft, roots, self.cfg.target_nodes, room)

    def finish(self, output):
        if self.store:
            self.lib.ms_add(self.h, ints(output), len(output))

    def draft_with(self, k, horizon, handoff):
        """get ready for a draft by policy k that is written only to count its calls; `undo` follows"""
        self.lib.ms_save(self.h)
        self.k, self.guide_calls, self.kept = k, 0, len(self.log)
        self.lib.ms_begin(self.h, k, horizon)
        handoff.engine = self

    def undo(self):
        self.lib.ms_restore(self.h)
        del self.log[self.kept:]

    # ---- logs and resume
    def weights(self):
        out = np.zeros(self.lib.ms_weights(self.h, None))
        self.lib.ms_weights(self.h, out.ctypes.data_as(DOUBLE))
        return out.tolist()

    def calls(self):
        return self.log

    def replay(self, prompt, run, horizon, limit):
        """Bring the decoder to its state after a finished run: every policy replays every draft and must need the logged calls."""
        self.start(prompt)
        for r in run["rounds"]:
            draft, calls, empty = r["draft"], (C.c_int * self.K)(*[-1] * self.K), (C.c_int * self.K)()
            self.choose_guide()
            assert self.guide == r.get("guide", self.guide), "the guide that follows from the logged calls is another one"
            self.lib.ms_replay(self.h, ints(draft), len(draft), min(horizon, limit - r["offset"]), calls, empty)
            assert list(calls) == list(r["V"]) and (not self.call_ms or list(empty) == list(r["E"])), "the replayed calls differ from the logged ones"
            self.settle(list(calls), list(empty))
            self.means = settled(self.means, list(calls), len(draft))
            self.observe(draft, r["main_accepted"], r["emitted"])
        self.finish(run["tokens"])


class NoMemory:
    """The same drafter without retrieval: every call yields one token"""

    def __init__(self, cfg, *_):
        self.cfg, self.log = cfg, []

    def start(self, prompt):
        self.log = []

    def build(self, *_):
        return []

    def learn(self, greedy, eos):
        self.log.append([len(greedy), 0, 0., 0, []])

    def observe(self, *_):
        pass

    def finish(self, output):
        pass

    def weights(self):
        return []

    def calls(self):
        return self.log

    def replay(self, *_):
        pass


def make(cfg, eos, vocab, documents):
    from mimir_engine import Engine
    return {"select": Selection, "none": NoMemory}.get(cfg.kind, Engine)(cfg, eos, vocab, documents)


def rule(cfg, q_ms, rate):
    return (Reference if cfg.stop == "reference" else Frozen)(q_ms, rate)
