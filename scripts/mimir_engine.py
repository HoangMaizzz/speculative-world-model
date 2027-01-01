"""Decoding with a memory engine in C++ (mimir_tree.hpp): the same decode loop for every way to rank the retrieval tree.

All tree arms of a MimirDraft session run through this file, fixed weights included. The production policy is written in
Python; timing it against a C++ ranker would credit MimirDraft with the language. The C++ fixed arm builds the same
trees as the Python policy (tests/test_mimir.py; CPU replay equal to the GPU logs on every round).

`run` follows frontier_e2e_core.run: same drafting (draft_round), stop rule, hedge nodes and verification."""

from collections import Counter
import ctypes as C
from dataclasses import dataclass, replace
import hashlib
from pathlib import Path
import shutil
import subprocess
import tempfile
from time import perf_counter

import numpy as np

HERE = Path(__file__).resolve().parent
INT, DOUBLE = C.POINTER(C.c_int), C.POINTER(C.c_double)


@dataclass(frozen=True)
class Config:
    kind: str = "fixed"         # fixed | bucket | mimir | tuned (fixed weights tuned jointly) | mimirx (mimir + one feature: the score of `tuned`)
    width: int = 32
    store: float = .75          # weight of the store and, unless `noise_weight` is set, of each noise store (fixed, bucket)
    noise: int = 0              # number of useless stores: same contexts, next token drawn from the same document
    noise_weight: float = .75
    drafts: float = 0.          # bucket only: weight of a source holding every old draft (0: no such source)
    lr: float = .2              # mimir only
    dev_weights: bool = False   # mimir only: start from the weights learned on the dev prompts
    routing: str = "fixed2"     # "fixed2": hedge nodes grown in the drafter's packets; "roots": hedge nodes read off the drafted chain alone; "fuse": none
    stop: str = "cost"          # "token": looks at every token of the greedy chain, same drafts for every policy; "": every draft runs to the horizon
    stores: int = 1             # separate stores, each with weight `store` when fixed; finished outputs join all of them
    freeze: int = 0             # mimir only: learn on this many requests, then keep the weights (0: always learn)
    target_nodes: int = 0       # nodes the target checks beside the draft, grown from the guide's memory (0: the 8 hedge nodes of `routing`)


FIXED, BUCKET, MIMIR = Config(), Config("bucket"), Config("mimir")
SPEED = {"fixed32": FIXED, "fixed64": replace(FIXED, width=64), "fixed64_store.25": replace(FIXED, width=64, store=.25),
         "fixed64_store.1": replace(FIXED, width=64, store=.1), "bucket64_drafts": replace(BUCKET, width=64, drafts=.25),
         "mimir32": MIMIR, "mimir64": replace(MIMIR, width=64), "mimir64_nolearn": replace(MIMIR, width=64, lr=0.),
         "mimir64_devfrozen": replace(MIMIR, width=64, lr=0., dev_weights=True)}
NOISE = {f"{name}_{k}": replace(cfg, noise=k, routing="fuse", stop="")
         for name, cfg in (("fixed", FIXED), ("mimir", MIMIR)) for k in (0, 1, 4)}
NOISE |= {"split_4": replace(FIXED, noise=4, store=.15, noise_weight=.15, routing="fuse", stop=""),
          "bucket_4": replace(BUCKET, noise=4, routing="fuse", stop="")}
SWITCH = {name: replace(cfg, width=64, stores=2, routing="fuse", stop="")
          for name, cfg in (("fixed64", FIXED), ("mimir64_frozen50", replace(MIMIR, freeze=50)), ("mimir64_continual", MIMIR))}

# Session 3. mimir64_mixfrozen starts from configs/mimir_mix_weights.json (the session passes them as `dev_weights`) and never learns.
HOLDOUT = {a: SPEED[a] for a in ("fixed32", "fixed64", "fixed64_store.1", "bucket64_drafts", "mimir64")} | {
    "mimir64_mixfrozen": replace(MIMIR, width=64, lr=0., dev_weights=True)}
SPEC = {a: SPEED[a] for a in ("fixed32", "fixed64", "bucket64_drafts", "mimir64")}

# Scenario 6 (script of 27/12/2026, evening): stop rule and hedge see the drafter's greedy chain only. mimir64_cost keeps the rule of sessions 1-8.
CHAIN = dict(width=64, routing="roots", stop="token")
SCENARIO6 = {"fixed64": replace(FIXED, **CHAIN), "tuned64": Config("tuned", **CHAIN), "bucket64_drafts": replace(BUCKET, drafts=.25, **CHAIN),
             "mimir64": replace(MIMIR, **CHAIN), "mimirx64": Config("mimirx", **CHAIN), "mimir64_cost": SPEED["mimir64"]}
# The same policies with the stop rule and hedge nodes of sessions 1-8 (sessions 10 and 11)
OLD_RULE = {f"{a}_cost": replace(SCENARIO6[a], routing="fixed2", stop="cost") for a in ("fixed64", "tuned64", "mimir64", "mimirx64")}

# Scenario 9 (script of 28/12/2026, evening). Stop rule with frozen costs: the rule of sessions 1-8 at the end of a drafter call, its two
# time constants measured once before the session on prompts outside the holdout. Hedge nodes read off the drafted chain. `select64` is the
# decoder of mimir_selection.py: K = 5 policies (10 with the useless sources: each with and without them) under the reference rule.
FROZEN = dict(width=64, routing="roots", stop="fixedcost")
SCENARIO9 = {"nomem": Config("none", width=1, routing="roots", stop="fixedcost"), "tuned64_fc": Config("tuned", **FROZEN), "mimir64_fc": replace(MIMIR, **FROZEN),
             "select64": Config("select", width=64, routing="roots", stop="reference")}
SCENARIO9 |= {f"{a}_noise4": replace(SCENARIO9[a], noise=4) for a in ("tuned64_fc", "mimir64_fc", "select64")}

# Test 4 on a GB10 (mimir_gb10.py): target of 32B
BIG = {a: SPEED[a] for a in ("fixed32", "fixed64", "bucket64_drafts", "mimir32", "mimir64")}


def library():
    """Compile once per machine and source version."""
    source = b"".join((HERE/n).read_bytes() for n in ("mimir_tree.hpp", "mimir_select.hpp", "mimir_engine.cpp"))
    path = Path(tempfile.gettempdir())/f"mimir_{hashlib.sha256(source).hexdigest()[:16]}.so"
    if not path.is_file():
        compiler = shutil.which("g++") or shutil.which("clang++")
        if not compiler:
            raise RuntimeError("g++ is needed to build the memory engine")
        partial = path.with_suffix(".tmp")
        subprocess.run([compiler, "-O3", "-march=native", "-std=c++17", "-shared", "-fPIC", "-pthread", str(HERE/"mimir_engine.cpp"), "-o", str(partial)], check=True)
        partial.replace(path)
    lib = C.CDLL(str(path))
    h = C.c_void_p
    for name, result, args in (
            ("me_new", h, [C.c_char_p, C.c_int, DOUBLE, C.c_int, C.c_int, C.c_double, C.c_double, C.c_int, C.c_double, C.c_int, INT, C.c_int, C.c_int]),
            ("me_free", None, [h]), ("me_add", None, [h, C.c_int, INT, C.c_int]), ("me_add_noise", None, [h, INT, C.c_int]),
            ("me_start", None, [h, INT, C.c_int]), ("me_build", C.c_int, [h, INT, C.c_int, C.c_int, INT, INT]),
            ("me_learn", None, [h, INT, C.c_int]), ("me_observe", None, [h, INT, C.c_int, C.c_int, INT, C.c_int]),
            ("rng_new", h, [C.c_int, C.c_int]), ("rng_free", None, [h]), ("rng_next", None, [h, INT, C.c_int, INT]),
            ("ms_new", h, [C.c_char_p, C.c_int, C.c_double, C.c_int, C.c_double, C.c_double, C.c_double, C.c_int, INT, C.c_int, C.c_int, C.c_int, C.c_int]),
            ("ms_free", None, [h]), ("ms_add", None, [h, INT, C.c_int]), ("ms_add_noise", None, [h, INT, C.c_int]), ("ms_add_extra", None, [h, C.c_int, INT, C.c_int]), ("ms_guide_empty", C.c_int, [h]), ("ms_threads", None, [h, C.c_int]), ("ms_save", None, [h]), ("ms_restore", None, [h]), ("ms_start", None, [h, INT, C.c_int]),
            ("ms_build", C.c_int, [h, C.c_int, INT, C.c_int, C.c_int, INT, INT]), ("ms_learn", None, [h, C.c_int, INT, C.c_int]),
            ("ms_begin", None, [h, C.c_int, C.c_int]), ("ms_set_guide", None, [h, C.c_int]), ("ms_follow", C.c_int, [h, C.c_int]), ("ms_replay", C.c_double, [h, INT, C.c_int, C.c_int, INT, INT]),
            ("ms_observe", None, [h, INT, C.c_int, C.c_int, INT, C.c_int]), ("ms_weights", C.c_int, [h, DOUBLE]),
            ("me_weights", C.c_int, [h, DOUBLE, DOUBLE]), ("me_calls", C.c_int, [h, INT, DOUBLE, DOUBLE]), ("me_freeze", None, [h]),
            *((f"{x}_target", C.c_int, [h, INT, C.c_int, C.c_int, DOUBLE, INT, INT, INT, C.c_double, C.c_int, C.c_int, INT, INT]) for x in ("me", "ms"))):
        getattr(lib, name).restype, getattr(lib, name).argtypes = result, args
    return lib


def ints(tokens):
    return (C.c_int * len(tokens))(*tokens)


def target_nodes(function, handle, draft, roots, budget, room):
    """Paths (from the start of the draft) that the target checks beside it: runner-up tokens, their continuations and those of the whole
    draft, the likeliest `budget` of them. `roots`: from draft_round. Continuations come from the memory behind `handle`; no drafter call."""
    from frontier_e2e_core import DECAY
    roots = sorted(roots, key=lambda r: -r[0])[:budget + 1]
    known = [t for _, _, tokens in roots for t in tokens]
    out, lengths = (C.c_int * (budget * 48))(), (C.c_int * budget)()
    n = function(handle, ints(draft), len(draft), len(roots), (C.c_double * len(roots))(*[r[0] for r in roots]), ints([r[1] for r in roots]), ints([len(r[2]) for r in roots]),
                 ints(known), DECAY, budget, room, out, lengths)
    paths, at = set(), 0
    for m in lengths[:n]:
        paths.add(tuple(out[at:at + m]))
        at += m
    return paths


class Engine:
    """One arm's memory and ranking state. `build` and `learn` are the policy interface of draft_round.
    `documents`: a list of texts, or with several stores one such list per store."""

    def __init__(self, cfg, eos, vocab, documents, dev_weights=None, seed=1):
        self.lib, self.cfg = library(), cfg
        assert not (cfg.noise and cfg.stores > 1)
        prior, self.started = (C.c_double * cfg.stores)(*[cfg.store] * cfg.stores), 0
        self.h = self.lib.me_new(cfg.kind.encode(), cfg.width, prior, cfg.stores, cfg.noise, cfg.noise_weight, cfg.drafts, 1, cfg.lr,
                                 vocab, ints(sorted(eos)), len(eos), seed)
        self.out, self.len = (C.c_int * (cfg.width * 16))(), (C.c_int * cfg.width)()
        parts = documents if cfg.stores > 1 else [documents]
        assert len(parts) == cfg.stores
        for store, part in enumerate(parts):
            for doc in part:
                buffer = ints(doc)
                self.lib.me_add(self.h, store, buffer, len(doc))
                if cfg.noise:
                    self.lib.me_add_noise(self.h, buffer, len(doc))
        if cfg.dev_weights:
            weights = np.asarray(dev_weights, float)
            assert len(weights) == self.lib.me_weights(self.h, None, None), "dev weights are for another set of sources"
            self.lib.me_weights(self.h, None, weights.ctypes.data_as(DOUBLE))

    def __del__(self):
        if getattr(self, "h", None):
            self.lib.me_free(self.h)

    def start(self, prompt):
        if self.cfg.freeze and self.started == self.cfg.freeze:
            self.lib.me_freeze(self.h)
        self.started += 1
        self.lib.me_start(self.h, ints(prompt), len(prompt))

    def build(self, ctx, sources, depth, cache_size, stats):
        n = self.lib.me_build(self.h, ints(ctx), len(ctx), depth, self.out, self.len)
        lengths = self.len[:n]
        tokens, at, paths = self.out[:sum(lengths)], 0, []
        for k in lengths:
            paths.append(tuple(tokens[at:at + k]))
            at += k
        return paths

    def learn(self, greedy, eos):
        self.lib.me_learn(self.h, ints(greedy), len(greedy))

    def observe(self, draft, accepted, emitted):
        self.lib.me_observe(self.h, ints(draft), len(draft), accepted, ints(emitted), len(emitted))

    def target_nodes(self, draft, roots, room):
        return target_nodes(self.lib.me_target, self.h, draft, roots, self.cfg.target_nodes, room)

    def finish(self, output):
        for store in range(self.cfg.stores):
            self.lib.me_add(self.h, store, ints(output), len(output))

    def weights(self):
        out = np.zeros(self.lib.me_weights(self.h, None, None))
        if len(out):
            self.lib.me_weights(self.h, out.ctypes.data_as(DOUBLE), None)
        return out.tolist()

    def calls(self):
        """[tokens produced, tree nodes, summed probability of the nodes, tokens missing from memory, log losses] per call."""
        n = self.lib.me_calls(self.h, None, None, None)
        info, mass, losses = np.zeros((n, 4), np.int32), np.zeros(n), np.zeros(n * 16)
        self.lib.me_calls(self.h, info.ctypes.data_as(INT), mass.ctypes.data_as(DOUBLE), losses.ctypes.data_as(DOUBLE))
        out, at = [], 0
        for (tokens, nodes, missed, k), m in zip(info.tolist(), mass.tolist()):
            out.append([tokens, nodes, round(m, 6), missed, [round(v, 5) for v in losses[at:at + k].tolist()]])
            at += k
        return out

    def replay(self, prompt, run, horizon, limit):
        """Bring the engine to its state after a finished run, without any model (used on resume)."""
        self.start(prompt)
        text, calls = tuple(prompt), iter(run["calls"])
        for r in run["rounds"]:
            draft, room, i = tuple(r["draft"]), min(horizon, limit - r["offset"]), 0
            while i < len(draft):
                n = next(calls)[0]
                self.lib.me_build(self.h, ints((text + draft[:i])[-8:]), min(8, len(text) + i), room - i - 1, self.out, self.len)
                self.learn(draft[i:i + n], None)
                i += n
            assert i == len(draft)
            self.observe(draft, r["main_accepted"], r["emitted"])
            text += tuple(r["emitted"])
        assert next(calls, None) is None
        self.finish(run["tokens"])


def run(q, p, prompt, engine, eos, limit, handoff=None, probe=None):
    """One request, timed from prefill to the output joining the store. `handoff` is the arm's stop-rule state.
    `probe`: called before every round of an untimed run, must leave everything as it was (mimir_packs.probes)."""
    from consensus_tree_core import sync
    from frontier_e2e_core import DRAFT, draft_round, verify
    from retrieval_alignment_core import LiveTarget, ids_tensor, longest_prefix
    cfg, select = engine.cfg, hasattr(engine, "replay_draft")       # select: mimir_selection.Selection
    assert (handoff is not None) == bool(cfg.stop)
    sync()
    start = perf_counter()
    prefix = tuple(prompt)
    engine.start(prefix)
    cache = q.model(ids_tensor(q, prefix[:-1]), use_cache=True).past_key_values
    verifier = LiveTarget(p, list(prefix))
    sync()
    tick = perf_counter()
    counts, rounds = Counter(prefill_ms=(tick - start) * 1000), []
    while len(prefix) - len(prompt) < limit and prefix[-1] not in eos:
        offset = len(prefix) - len(prompt)
        remaining = limit - offset
        packets = counts["draft_forwards"]
        if probe:
            probe(len(rounds), cache, prefix, min(DRAFT, remaining))
        if select:
            engine.draw(min(DRAFT, remaining), handoff)
        roots = [] if cfg.target_nodes else None
        draft, branches, _, commit = draft_round(q, cache, prefix, min(DRAFT, remaining), eos, None, "", cfg.routing, engine,
                                                 counts, handoff, None, None, False, cfg.width, roots)
        if roots is not None:
            stamp = perf_counter()
            branches = engine.target_nodes(draft, roots, remaining)
            counts["target_build_ms"] += (perf_counter() - stamp) * 1000
        sync()
        drafted = perf_counter()
        if select:
            engine.replay_draft(draft, counts["draft_forwards"] - packets)      # on the CPU while the target checks the draft
        emitted, accepted = verify(verifier, draft, branches, eos, remaining, counts)
        sync()
        verified = perf_counter()
        extra = engine.join(counts) if select else {}
        common = longest_prefix(draft, emitted)
        commit(emitted, common)
        if handoff is not None:
            handoff.observe_round(common, len(draft), len(emitted), (verified - tick) * 1000, (verified - drafted) * 1000)
        engine.observe(draft, common, emitted)
        prefix += tuple(emitted)
        assert verifier.cache.get_seq_length() + len(verifier.pending) == len(prefix)
        counts.update(rounds=1, accepted=accepted, main_accepted=common, draft_tokens=len(draft), verifier_branch_nodes=len(branches),
                      p_branch_wins=accepted > common, draft_ms=(drafted - tick) * 1000, verify_ms=(verified - drafted) * 1000)
        rounds.append(dict(offset=offset, draft=draft, emitted=emitted, accepted=accepted, main_accepted=common,
                           q_packets=counts["draft_forwards"] - packets, **extra) | (dict(nodes=len(branches)) if cfg.target_nodes else {}))
        tick = perf_counter()
        counts["maintenance_ms"] += (tick - verified) * 1000
    sync()
    stamp = perf_counter()
    engine.finish(prefix[len(prompt):])
    end = perf_counter()
    counts["index_update_ms"], counts["wall_ms"] = (end - stamp) * 1000, (end - start) * 1000
    return dict(tokens=list(prefix[len(prompt):]), counts=dict(counts), rounds=rounds, calls=engine.calls())     # calls: read after the clock
