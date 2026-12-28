"""MimirDraft as a decoder that chooses among ranking policies by replaying its own drafts (scenario 9, script of 28/12/2026).

Every round
  draw       one of K policies, with probability proportional to exp(-gamma * C_k), C_k: drafter calls policy k would have needed so far,
             gamma = 2 sqrt(ln K / ((H - 1)^2 + D)), D: sum over earlier rounds of (largest - smallest V)^2. No parameter to choose.
  draft      with that policy. The draft ends where the reference rule says (`Reference`): never where the drawn policy would have ended it.
  replay     while the target checks the draft on the GPU, one CPU thread counts the calls V_k that each policy needs for this draft.
The sums start at zero when a session starts and are kept across prompts. The policy that drafted has V_k = its own calls, the guide (pi_0)
has the calls counted by the rule, so K - 2 policies are replayed after the draft (K - 1 when the guide drafts).

Reference rule: the guide, the tuned fixed policy, is replayed on the tokens as they are drafted. Where one of its calls ends, the cost rule
is evaluated with frozen costs and the running mean of tokens per call of that replay. If it says stop, later tokens of the packet are
dropped before any memory sees them. Hence the drafts are those of the guide alone, whichever policy is drawn."""

from concurrent.futures import ThreadPoolExecutor
import ctypes as C
import math
from random import Random
from time import perf_counter

import numpy as np

from frontier_e2e_core import DRAFT, Handoff
from mimir_engine import DOUBLE, ints, library

KINDS = ("fixed", "bucket", "tuned", "mimir", "mimirx")       # tuned: the guide
GUIDE = KINDS.index("tuned")
STORE, NOISE_WEIGHT, OLD_DRAFTS = .75, .75, .25              # fixed and bucket: the weights of fixed64 and bucket64_drafts


class Frozen(Handoff):
    """The cost rule at the end of the arm's own drafter calls, with q_ms and rate fixed in advance"""

    def __init__(self, q_ms, rate):
        super().__init__(mode="fixedcost")
        self.q_ms, self.rate = q_ms, rate


class Reference(Frozen):
    """The same rule evaluated at the ends of the guide's calls; `engine`: the Selection that replays the guide"""

    def __init__(self, q_ms, rate):
        super().__init__(q_ms, rate)
        self.mode, self.engine, self.stopped = "reference", None, False

    def start_round(self):
        super().start_round()
        self.stopped = False

    def follow(self, token):
        produced = self.engine.follow(token)
        if produced:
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


def rate_of(K, spread):
    return 2 * math.sqrt(math.log(K) / ((DRAFT - 1) ** 2 + spread))


def probabilities(totals, spread):
    gamma, low = rate_of(len(totals), spread), min(totals)
    w = [math.exp(-gamma * (c - low)) for c in totals]
    return [x / sum(w) for x in w]


def bound(K, spread):
    """Most by which sum_t <p_t, V_t> can exceed the calls of the best policy: sqrt(ln K ((H-1)^2 + D)). Derivation: exponential weights with
    a falling rate lose at most ln K / gamma_T + sum gamma_t s_t^2 / 8, s_t the spread of round t; both halves are at most half the root."""
    return math.sqrt(math.log(K) * ((DRAFT - 1) ** 2 + spread))


class Selection:
    """Memory, K policies and the state of the draw; `build` and `learn` are the policy interface of draft_round (the drawn policy)."""

    def __init__(self, cfg, eos, vocab, documents, seed=1):
        self.lib, self.cfg, self.seed = library(), cfg, seed
        self.names = KINDS if not cfg.noise else tuple(k + "+" for k in KINDS) + KINDS
        self.K, self.guide = len(self.names), self.names.index("tuned")
        self.h = self.lib.ms_new(",".join(self.names).encode(), cfg.width, STORE, cfg.noise, NOISE_WEIGHT, OLD_DRAFTS, cfg.lr, vocab, ints(sorted(eos)), len(eos), self.guide, seed)
        self.out, self.len = (C.c_int * (cfg.width * 16))(), (C.c_int * cfg.width)()
        for doc in documents:
            buffer = ints(doc)
            self.lib.ms_add(self.h, buffer, len(doc))
            if cfg.noise:
                self.lib.ms_add_noise(self.h, buffer, len(doc))
        self.totals, self.spread, self.round = [0] * self.K, 0, 0
        self.pool, self.job, self.log = ThreadPoolExecutor(1), None, []

    def __del__(self):
        if getattr(self, "pool", None):
            self.pool.shutdown(wait=True)
        if getattr(self, "h", None):
            self.lib.ms_free(self.h)

    # ---- one request
    def start(self, prompt):
        self.log = []
        self.lib.ms_start(self.h, ints(prompt), len(prompt))

    def draw(self, horizon, handoff):
        self.p = probabilities(self.totals, self.spread)
        u, self.k = Random(f"{self.seed}:{self.round}").random(), 0         # one number per round: a resumed session draws the same
        for self.k, x in enumerate(self.p):
            u -= x
            if u < 0:
                break
        self.horizon, self.guide_calls = horizon, 0
        self.lib.ms_begin(self.h, self.k, horizon)
        handoff.engine = self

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
        calls = (C.c_int * self.K)(*[-1] * self.K)
        calls[self.guide], calls[self.k] = self.guide_calls, packets
        self.job = self.pool.submit(self.lib.ms_replay, self.h, ints(draft), len(draft), self.horizon, calls), calls

    def join(self, counts):
        begun = perf_counter()
        job, calls = self.job
        spent, waited = job.result(), 1000 * (perf_counter() - begun)
        V = list(calls)
        row = dict(policy=self.k, p=[round(x, 6) for x in self.p], V=V, replay_ms=round(spent, 4), wait_ms=round(waited, 4))
        self.settle(V)
        counts.update(select_replay_ms=spent, select_wait_ms=waited)
        return row

    def settle(self, V):
        self.totals = [c + v for c, v in zip(self.totals, V, strict=True)]
        self.spread += (max(V) - min(V)) ** 2
        self.round += 1

    def observe(self, draft, accepted, emitted):
        self.lib.ms_observe(self.h, ints(draft), len(draft), accepted, ints(emitted), len(emitted))

    def finish(self, output):
        self.lib.ms_add(self.h, ints(output), len(output))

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
            draft, calls = r["draft"], (C.c_int * self.K)(*[-1] * self.K)
            self.lib.ms_replay(self.h, ints(draft), len(draft), min(horizon, limit - r["offset"]), calls)
            assert list(calls) == list(r["V"]), "the replayed calls differ from the logged ones"
            self.settle(list(calls))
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
