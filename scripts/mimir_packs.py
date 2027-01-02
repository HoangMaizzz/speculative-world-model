"""MimirDraft, Kaggle sessions 14 to 21: scenarios 10 and 11 of the script of 29/12/2026 (7th version; package A2 and D: 9th, 30/12) and scenario 12
(10th version, 31/12) and scenario 13 (12th version, 1/1/2027; what was added to package A: 13th, 2/1), one process per package.

  session 14   --pack A  scenario 11 A, Qwen2.5-1.5B -> 7B, 300 holdout prompts: memory added to a decoder that lacks it. A1-A10.
               --pack L  scenario 10 B on T4, Llama-3.2-1B -> 3.1-8B, 200 math prompts: selection beside the published baselines (DFlash: GB10 only)
  session 15   --pack B  scenario 11 B, the 300 holdout prompts: what the reference rule costs. B1-B9, then MimirDraft with each remedy (B10, B11)
               --pack C  scenario 11 C, the 300 holdout prompts: harmful memory. C0 (pi_0 without the added source, the anchor) and C1-C8
  session 16   --pack M  scenario 11 A2, the 300 holdout prompts: a useful store that comes with bad sources. M1-M8
               --pack D  scenario 11 D, the 300 holdout prompts to 1,024 tokens: the target and MimirDraft of session 12; right or wrong answers
                         (mimir_quality.py) and, where an output leaves the target's, the logits in FP32
               --pack R  if time is left, on the first 100 holdout prompts: 200 rounds of M5 drafted by every policy from one state (how far a
                         replayed number of calls is from a real one), then M5 in 3 orders of the prompts (R0-R2) with 3 seeds of the draw (S1-S3)
  session 17   --pack N  scenario 12, the 300 holdout prompts: a guide that changes, and nodes for the target. N1-N9 of the script and N10, the guide of
                         N6 alone: what the nodes give without any selection. Before it, N7 with 3 seeds of the draw on 20 prompts outside the
                         holdout (seeds_N.json) and the same rounds rebuilt from the log alone.
  session 18   --pack P  scenario 13 A, the 300 holdout prompts: 32 subsets of the new sources (a store and 4 useless ones). P1-P9 of the script and
                         P10, the learned policy that reads the store alone: what switching the useless sources off can give at best
               --pack U  scenario 13 B, the 300 holdout prompts: the cells that the table "Adding sources" lacks. U0 is M1
  session 19   --pack V  scenario 13 A, added on 2/1: what selection gives over one policy under the SAME guide. P1, P3 and P4 again beside P10 (the learned
                         policy with all five sources writes every draft, P1 ends it) and P11 (a draw between P1 and that policy). These are the
                         names of the script; the P10 of package P (session 18) is another arm
               --pack Q  the same with the store in the guide and only the four useless sources to add: Q1-Q5
               --pack O  P1, P3, P10, P11 again on the first 100 holdout prompts: O1-O3, each with an order of the prompts and a seed of its own
               --pack E  scenario 13 E: 2,000 rounds drafted by every policy from one state, for M5 (fixed guide) and for N4 (moving guide)
  session 20   --pack T  scenario 13 D, the 480 questions of Spec-Bench (560 requests) as one stream, the math store: the target, Token Recycling, T1-T4 of
                         the script and T5, MimirDraft with a guide that changes
  session 21   --pack I  scenario 13 C, Qwen, the 300 holdout prompts: the main table with 32 nodes for the target, with and without four useless sources
               --pack J  the same table on Llama-3.2-1B -> 3.1-8B, 200 math prompts. moving and moving_noisy are added to the script's rows
  on a GB10    G, H      scenario 10, parts A and B (mimir_gb10_select.py), and package N once more

Policies are named "kind:sources" (mimir_select.hpp): h request, s store + earlier outputs, r rejected suffixes, d old drafts, n four useless
sources (those of session 12: noise 4, seed 1, on the 6,032 texts), w x y z one of these four, 0-2 the real sources of mimir_sources.py in package C, 0-3 in package M four
unrelated texts of the replay (configs/mimir_unrelated.json.gz, from mimirdraft-noise-sources.zip: dialogue answers, summaries, news articles,
dialogue questions). An arm with one policy is its own guide.

Arms with `prices` draw on time (Corollary A.18): a policy's calls count c_k ms each. c_k depends on whether the policy reads the store and on how
many other new sources it reads; `measure_prices` runs one policy of each of the ten kinds alone on the 20 prompts outside the evaluation and
fits c = a + b [store] + g (other sources), g >= 0, to the nine learned ones, so that noise in the clock cannot make a source look free.

Constants of the stop rule (C_Q ms per drafter call, kappa tokens per ms) belong to a guide: 20 prompts outside the evaluation, the guide alone
with the running rule, the first 4 left out. A1, A3 and A5 use `nomem` of session 13. Llama has no spare prompts: its 20 are questions of the
store, decoded with a store that lacks their own answers. Package B first chooses the number of nodes for the target on 60 prompts outside
the holdout (NODES; 16 unless another number is at least 0.5% faster).

The Qwen packages do not run the target: its outputs were the same in sessions 12 and 13 on all 300 prompts, and those are the reference.
How fast A1 is beside the target: session 13 (nomem_own / target_ar, 1.578).
Checks, resume and files: mimir_session.py. Predictions: docs/MEMORY_E2E_PREDICTIONS.vi.md from P198 on. Scoring: mimir_score11.py.
Exit code 3: paused at the time budget; run again with --resume."""

import argparse
from collections import Counter
import copy
from dataclasses import asdict, dataclass, replace
import gzip
from itertools import combinations
import json
from pathlib import Path
from random import Random
import subprocess
import sys
from time import perf_counter
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))

from mimir_engine import OLD_RULE, SCENARIO6, SPEED, Config
from mimir_selection import KINDS
from mimir_session import LIMIT, RECYCLING, TARGET, pack, phase, restore

ROOT = Path(__file__).resolve().parents[1]
SESSION = dict(A=14, L=14, B=15, C=15, M=16, D=16, R=16, N=17, P=18, U=18, V=19, Q=19, O=19, E=19, T=20, I=21, J=21)
LIMITS = dict(D=1024)       # new tokens per prompt; the other packages: LIMIT
SUFFIX = "suffix_decoding+mem_all"
CALIBRATION, SKIP, SOURCES = 20, 4, 4
NODES, CHOICE_PROMPTS, MARGIN = (16, 8, 32), 60, .005
NOMEM_S13 = dict(q_ms=31.225846652695996, rate=0.025341200010602583, source="nomem of costs.json, session 13")
CALL_MS = (31.2, 37.4)      # ms of a drafter call without and with a tree, given by the script for A3 and A5
TRANSFORMS = ("other_model", "old_code", "other_format")
UNRELATED = ("dialogue_answers", "summaries", "news_articles", "dialogue_questions")
ORDERS, REPEATED, PROBES = ("R0", "R1", "R2"), 100, 200
AGAIN, PROBES_E, PROBE_HOURS = ("O1", "O2", "O3"), 2000, 1.2       # package O: order k and seed k; package E: rounds, and the time one of its two runs must have left
WP, SEEDS, SEEDED = 32, (1, 2, 3), 20       # nodes for the target in scenario 12; package N first: seeds of the draw, prompts they run on
THREADS, TIMED = 2, 100     # scenario 13: CPU threads of a replay; prompts of P4 whose replays are timed again with one thread and with two
NEW = dict(useless="wxyz", real="0123")     # letters of the four sources that come with the store


@dataclass(frozen=True)
class Decoder(Config):
    policies: tuple = ()        # names of mimir_select.hpp
    guide: str = ""             # the policy whose replay ends the drafts
    costs: str = ""             # which constants (CONSTANTS); "": running costs
    text_rate: bool = False     # kappa follows the text (mimir_selection.Frozen, call_ms)
    call_ms: tuple = ()         # draw on time instead of calls
    draw_seed: int = 0          # seed of the draw (0: the usual one)
    means: bool = False         # tokens per call: one running mean for each policy (mimir_selection.Means)
    moving: bool = False        # the guide of a round is the policy with the fewest calls so far (with `prices`: the least time)
    prices: str = ""            # draw on time: each policy's calls count what measure_prices found for its kind of sources ("useless" or "real")
    replay_threads: int = 1
    always: str = ""            # no draw: this policy writes every draft, the guide still ends it


def lineup(*policies, guide=None, costs, **more):
    noise = SOURCES if any(set("nwxyz") & set(p.split(":")[1]) for p in policies if ":" in p) else 0
    learns = any(p.startswith("mimir") for p in policies)       # mimir_session.check wants the weights of a "select" arm to move
    return Decoder(kind="select" if learns else "alone", width=64, routing="roots", stop="reference", noise=noise,
                   policies=tuple(policies), guide=guide or policies[0], costs=costs, **more)


def five(sources):
    return tuple(f"{k}:{sources}" for k in KINDS)


def scenario12(*policies, costs="scored_noisy", **more):
    """N2 to N10 share one pair of constants, the text rate and the means per policy: they differ in the policies, the guide and the target's nodes"""
    return lineup(*policies, costs=costs, text_rate=True, means=True, **more)


def learned(store, letters=""):
    """the learned policy with the tuned score, on the request, rejected suffixes, old drafts and these new sources"""
    return f"mimirx:h{'s' * store}rd{letters}"


def subsets(kind):
    """31 policies: one for every subset but the empty one of the store and the four other sources; the whole set comes last"""
    some = [(s, "".join(c)) for n in range(5) for c in combinations(NEW[kind], n) for s in (False, True)]
    return tuple(learned(*x) for x in sorted(some[1:], key=lambda x: x[0] + len(x[1])))


def shape(policy):
    """what the time of a call depends on: (reads the store, number of other new sources), written "s2" or "-2"; the decoder that is
    there already, with fixed weights: "none" without the store, "full" with it"""
    kind, _, letters = policy.partition(":")
    others = SOURCES if "n" in letters else sum(c in "wxyz0123" for c in letters)
    if kind == "tuned" and not others:
        return "full" if "s" in letters else "none"
    return f"{'s' if 's' in letters else '-'}{others}"


def plain(cfg, costs="", **more):
    return Decoder(**asdict(replace(cfg, **more)), costs=costs)


FAR = "0123"
FULL, BARE, USELESS, NOISY = "tuned:hsrd", "tuned:hrd", "tuned:n", "tuned:hsrdn"
FIXED2, ROOTS = dict(routing="fixed2"), dict(routing="roots")
TUNED, SCORED = replace(SCENARIO6["tuned64"], stop="fixedcost"), replace(SCENARIO6["mimirx64"], stop="fixedcost")

ARMS = dict(
    A={"A1": lineup("none", costs="nomem_s13"),
       "A2": lineup(FULL, costs="full"),
       "A3": lineup("none", *five("hsrd"), costs="nomem_s13", call_ms=CALL_MS),
       "A4": lineup(USELESS, costs="useless"),
       "A5": lineup("none", *five("n"), costs="nomem_s13", call_ms=CALL_MS),
       "A6": lineup(BARE, costs="bare"),
       "A7": lineup(FULL, costs="full"),            # the decoder of A2 again: what two runs of one arm differ by
       "A8": lineup(BARE, *five("hsrd"), costs="bare"),
       "A9": lineup("tuned:hrdn", costs="bare_noisy"),
       "A10": lineup(BARE, *five("hrdn"), costs="bare")},
    L={"nomem": lineup("none", costs="nomem"),
       "tuned_cost": plain(OLD_RULE["tuned64_cost"]),
       "select": lineup(*five("hsrd"), guide=FULL, costs="full"),
       "select_bare": lineup(*five("hrd"), guide=BARE, costs="bare"),
       "tuned_noisy": lineup(NOISY, costs="noisy"),
       "select_noisy": lineup(*five("hsrdn"), *five("hsrd"), guide=FULL, costs="full")},
    B={"B1": plain(OLD_RULE["tuned64_cost"]),
       "B2": plain(OLD_RULE["tuned64_cost"], target_nodes=16),
       "B3": plain(OLD_RULE["tuned64_cost"], **ROOTS),
       "B4": plain(TUNED, "inline", **FIXED2),
       "B5": plain(TUNED, "full"),
       "B6": replace(plain(TUNED, "full"), text_rate=True),
       "B7": replace(plain(TUNED, "full", target_nodes=16), text_rate=True),
       "B8": plain(SPEED["mimir64"], noise=SOURCES),
       "B9": plain(SCORED, "scored"),
       "B10": lineup(*five("hsrd"), guide=FULL, costs="full", text_rate=True),
       "B11": lineup(*five("hsrd"), guide=FULL, costs="full", text_rate=True, target_nodes=16)},
    C={"C0": lineup(FULL, costs="full"),
       "C1": lineup(NOISY, costs="noisy"),
       "C2": lineup(*five("hsrdn"), *five("hsrd"), guide=NOISY, costs="noisy"),
       **{f"C{3+k}": lineup(f"tuned:hsrd{k}", costs=f"real{k}") for k in range(3)},
       **{f"C{6+k}": lineup(*five(f"hsrd{k}"), *five("hsrd"), guide=FULL, costs="full") for k in range(3)}},
    M={"M1": lineup(BARE, costs="bare"),
       "M2": lineup(NOISY, costs="noisy"),
       "M3": lineup(BARE, NOISY, costs="bare"),
       "M4": lineup("mimirx:hsrdn", costs="scored_noisy"),
       "M5": lineup(BARE, *five("hsrdn"), costs="bare"),
       "M6": lineup(BARE, "tuned:hsrd" + FAR, costs="bare"),
       "M7": lineup(BARE, *five("hsrd" + FAR), costs="bare"),
       "M8": lineup(BARE, *five("hrd"), costs="bare")},
    D={"select": lineup(*five("hsrd"), guide=FULL, costs="full")},
    R={f"S{k}": lineup(BARE, *five("hsrdn"), costs="bare", draw_seed=k) for k in (1, 2, 3)},
    N={"N1": lineup(BARE, costs="bare"),
       "N2": scenario12("mimirx:hsrdn"),
       "N3": scenario12(BARE, *five("hsrdn")),
       "N4": scenario12(BARE, *five("hsrdn"), moving=True),
       "N5": scenario12("mimirx:hsrdn", target_nodes=WP),
       "N6": scenario12(BARE, *five("hsrdn"), target_nodes=WP),
       "N7": scenario12(BARE, *five("hsrdn"), moving=True, target_nodes=WP),
       "N8": scenario12(*five("hsrd"), guide=FULL, target_nodes=WP),
       "N9": scenario12(*five("hsrd"), moving=True, target_nodes=WP),
       "N10": scenario12(BARE, target_nodes=WP)})
# Scenario 13 (12th version of the script, 1/1/2027). P3 is N3: it draws on calls, as in session 17. U: constants as in package M where the script
# names an arm of it; a guide that moves needs the text rate (U4). One moving and one fixed guide, never both in a claim about equal target calls.
EVERY, REAL4 = dict(policies=(BARE, *subsets("useless"))), "mimirx:hsrd" + FAR
ARMS["P"] = {"P1": scenario12(BARE), "P2": ARMS["N"]["N2"], "P3": replace(ARMS["N"]["N3"], replay_threads=THREADS),
             "P4": scenario12(*EVERY["policies"], prices="useless", replay_threads=THREADS), "P5": scenario12(*EVERY["policies"], moving=True, prices="useless", replay_threads=THREADS),
             "P6": ARMS["N"]["N10"], "P7": ARMS["N"]["N5"], "P10": scenario12(learned(True))}
ARMS["P"] |= {"P8": replace(ARMS["P"]["P4"], target_nodes=WP), "P9": replace(ARMS["P"]["P5"], target_nodes=WP)}
ARMS["P"] = {a: ARMS["P"][a] for a in (f"P{k}" for k in range(1, 11))}
ARMS["U"] = {"U0": ARMS["M"]["M1"],
             "U1": lineup("tuned:hsrd" + FAR, costs="real_all"), "U2": lineup(REAL4, costs="scored_real"), "U3": replace(ARMS["M"]["M7"], replay_threads=THREADS),
             "U4": scenario12(BARE, *five("hsrd" + FAR), costs="scored_real", moving=True, replay_threads=THREADS),
             "U5": lineup(BARE, *subsets("real"), costs="bare", prices="real", replay_threads=THREADS),
             "U6": lineup(learned(True), costs="scored_store"), "U7": lineup(BARE, FULL, costs="bare"),
             "U8": lineup("mimirx:hrdn", costs="scored_useless"), "U9": lineup(BARE, "tuned:hrdn", costs="bare")}
# Scenario 13, 13th version (2/1/2027). V and Q: one guide, one pair of constants, one start; what differs is who writes the drafts. Q4: 16 subsets of
# the useless sources, the empty one being the decoder that is there already, as in P4.
ALL = learned(True, "n")
ARMS["V"] = {a: ARMS["P"][a] for a in ("P1", "P3", "P4")} | {"P10": scenario12(BARE, ALL, always=ALL), "P11": scenario12(BARE, ALL)}
ARMS["Q"] = {"Q1": scenario12(FULL), "Q2": scenario12(FULL, ALL, always=ALL), "Q3": scenario12(FULL, ALL),
             "Q4": scenario12(FULL, *(x for x in subsets("useless") if "s" in x and x != learned(True)), prices="useless", replay_threads=THREADS), "Q5": ARMS["P"]["P2"]}
ARMS["O"] = {a: ARMS["V"][a] for a in ("P1", "P3", "P10", "P11")}
ARMS["E"] = {"M5": ARMS["M"]["M5"], "N4": ARMS["N"]["N4"]}
_store = dict(costs="scored_store", target_nodes=WP)
ARMS["T"] = {"T1": scenario12(BARE, **_store), "T2": scenario12(FULL, **_store), "T3": scenario12(learned(True), **_store),
             "T4": scenario12(BARE, *five("hsrd"), **_store), "T5": scenario12(BARE, *five("hsrd"), moving=True, **_store)}
_noisy = (*five("hsrdn"), *five("hsrd"))        # as select_noisy of package L: every kind with and without the four useless sources
ARMS["I"] = ARMS["J"] = {
    "select": ARMS["N"]["N8"], "select_noisy": scenario12(*_noisy, guide=FULL, target_nodes=WP), "moving": ARMS["N"]["N9"], "moving_noisy": scenario12(*_noisy, guide=FULL, moving=True, target_nodes=WP),
    "tuned": scenario12(FULL, target_nodes=WP), "tuned_noisy": scenario12(NOISY, target_nodes=WP), "tuned_cost": plain(OLD_RULE["tuned64_cost"], target_nodes=WP),
    "learned_cost": plain(OLD_RULE["mimirx64_cost"], target_nodes=WP), "learned": scenario12(learned(True), target_nodes=WP)}
# Scenario 10 on a GB10: the rows of the script, then the decoder of scenario 12 with and without the store, and the tuned policy with the target's
# nodes, which need no selection. H (Llama) also runs DFlash (mimir_gb10_select.py).
ARMS["G"] = ARMS["H"] = {**ARMS["L"], "tuned_cost32": plain(OLD_RULE["tuned64_cost"], target_nodes=WP), "moving32": ARMS["N"]["N9"], "moving32_bare": scenario12(*five("hrd"), moving=True, target_nodes=WP)}

# constants -> the arm that is measured, alone and with the running rule
CONSTANTS = dict(nomem=lineup("none", costs=""), full=lineup(FULL, costs=""), useless=lineup(USELESS, costs=""), bare=lineup(BARE, costs=""),
                 bare_noisy=lineup("tuned:hrdn", costs=""), noisy=lineup(NOISY, costs=""), inline=plain(OLD_RULE["tuned64_cost"]), scored=plain(OLD_RULE["mimirx64_cost"], **ROOTS), scored_noisy=lineup("mimirx:hsrdn", costs=""),
                 **{f"real{k}": lineup(f"tuned:hsrd{k}", costs="") for k in range(3)},
                 real_all=lineup("tuned:hsrd" + FAR, costs=""), scored_real=lineup(REAL4, costs=""), scored_store=lineup(learned(True), costs=""), scored_useless=lineup("mimirx:hrdn", costs=""))
SAME = dict(A=(("A1", "A3", "A5"), ("A6", "A8", "A10"), ("A2", "A7")), L=(), B=(("B6", "B10"), ("B7", "B11")), C=(("C1", "C2"), ("C0", "C6", "C7", "C8")),
            M=(("M1", "M3", "M5", "M6", "M7", "M8"),), D=(), R=(("S1", "S2", "S3"),), N=(("N10", "N6"),), G=(), H=(),
            P=(("P1", "P3", "P4"), ("P6", "P8")), U=(("U0", "U3", "U5", "U7", "U9"),),
            V=(("P1", "P3", "P4", "P10", "P11"),), Q=(("Q1", "Q2", "Q3", "Q4"),), O=(("P1", "P3", "P10", "P11"),), E=(), T=(("T1", "T4"),), **dict.fromkeys("IJ", (("tuned", "select", "select_noisy"),)))
PUBLIC = dict.fromkeys("LGHIJ", (SUFFIX, RECYCLING))
LLAMA, BORROW = ("L", "H", "J"), dict(R="M", N="G", Q="V", O="V")       # packages on Llama; packages that take constants and prices from an earlier one of their session
RECORDED = ("A", "B", "C", "M", "R", "N", "P", "U", "V", "Q", "O")      # packages checked against the recorded outputs of the target


def needed(name):
    return [k for k in CONSTANTS if any(c.costs == k for c in ARMS[name].values())]


def spare(documents, count=CALIBRATION):
    """Llama: `count` questions of the store, half per dataset, and the store without their answers"""
    with ZipFile(ROOT/"experiments/archive/memory_corpus_llama.zip") as z:
        rows = [r for r in map(json.loads, z.open("outputs.jsonl")) if r["role"] == "memory"]
    chosen, taken = [], {}
    for r in rows:
        if taken.setdefault(r["dataset"], 0) < count // 2:
            taken[r["dataset"]] += 1
            chosen.append(r)
    answers = {tuple(r["output_tokens"]) for r in chosen}
    rest = [d for d in documents if tuple(d) not in answers]
    assert len(chosen) == count and len(documents) - len(rest) == count
    return [(r["id"], r["dataset"], r["prompt_tokens"]) for r in chosen], rest


def workload(name):
    """prompts, prompts outside the evaluation, the store they are decoded with, the store, extra sources, EOS ids, model revisions"""
    if name in LLAMA:
        from mimir_session5 import workload as llama
        prompts, documents, eos, models = llama("llama")
        outside, store = spare(documents)
        assert not {i for i, _, _ in outside} & {i for i, _, _ in prompts}
        return prompts, outside, store, documents, (), eos, models
    import mimir_scenario9b
    prompts, outside, documents, _, eos, models = mimir_scenario9b.workload()
    extras = ()
    if name == "T":
        import mimir_session3
        documents = mimir_session3.workload()[1]["spec"]
        return spec_requests(models), outside, documents, documents, extras, eos, models
    if name == "C":
        import mimir_sources
        assert mimir_sources.NAMES == TRANSFORMS
        extras = tuple(mimir_sources.load().values())
    if name in ("M", "U"):
        texts = json.loads(gzip.decompress((ROOT/"configs/mimir_unrelated.json.gz").read_bytes()))
        extras = tuple(texts[n] for n in UNRELATED)
    if name in "RO":
        prompts = prompts[:REPEATED]
    return prompts, outside, documents, documents, extras, eos, models


def spec_requests(models):
    """the 560 requests of sessions 3 and 4, one stream; their tokens must be those of the two runs"""
    import hashlib
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer
    from mimir_session3 import spec_prompts
    from model_families import FAMILIES
    target = FAMILIES["qwen"]["target"]
    tokenizer = AutoTokenizer.from_pretrained(snapshot_download(target, revision=models[target], allow_patterns=["*.json", "*.txt"]), local_files_only=True)

    def encode(text):
        return tokenizer(tokenizer.apply_chat_template([dict(role="user", content=text)], tokenize=False, add_generation_prompt=True), add_special_tokens=False).input_ids
    out = []
    for part, (ids, digest) in spec_manifests().items():
        rows = spec_prompts(encode, part)
        assert [i for i, _, _ in rows] == ids and hashlib.sha256(json.dumps([t for _, _, t in rows]).encode()).hexdigest() == digest, "the requests differ from those of sessions 3 and 4"
        out += rows
    return out


def spec_manifests():
    """{half: (ids of its requests in order, digest of their tokens)}"""
    found = {}
    for part in (1, 2):
        with ZipFile(ROOT/f"experiments/mimir_session{part + 2}/mimir_session{part + 2}.zip") as z:
            m = json.loads(z.read("manifest.json"))
        found[part] = m["prompts"]["spec"], m["prompt_tokens_sha256"]["spec"]
    return found

def known_targets():
    """the target's outputs on the holdout prompts, from session 13 (the same as those of session 12)"""
    with ZipFile(ROOT/"experiments/mimir_session13/mimir_session13.zip") as z:
        rows = [json.loads(z.read(n)) for n in z.namelist() if n.startswith("scenario9b/")]
    return {r["id"]: r["runs"][TARGET]["tokens"] for r in rows}


def make(cfg, eos, vocab, documents, extras=(), prices=None):
    """`prices`: ms per drafter call by `shape`, for the arms that draw on time"""
    from mimir_engine import Engine
    from mimir_selection import Selection
    engine = Selection(cfg, eos, vocab, documents, extras=extras) if cfg.policies else Engine(cfg, eos, vocab, documents)
    return engine.price([prices[shape(p)] for p in cfg.policies]) if cfg.prices else engine


def stop_rule(cfg, costs):
    from frontier_e2e_core import Handoff
    from mimir_selection import Frozen, Means, Reference
    if not cfg.costs:
        return Handoff(mode=cfg.stop)
    c = costs[cfg.costs]
    pace = dict(call_ms=(c["q_ms"], c["p_ms"])) if cfg.text_rate else dict(rate=c["rate"])
    if cfg.means:
        return Means(c["q_ms"], len(cfg.policies), **pace)
    return (Reference if cfg.stop == "reference" else Frozen)(c["q_ms"], **pace)


def calibrate(out, name, prompts, documents, extras, eos, q, p, limit):
    """costs_<pack>.json: the constants this package needs, each measured on its own guide"""
    from benchmark_online_corpus import atomic
    from frontier_e2e_core import Handoff
    from mimir_engine import run
    path = out/f"costs_{name}.json"
    costs = json.loads(path.read_bytes()) if path.is_file() else {}
    earlier = out/f"costs_{BORROW.get(name)}.json"
    if not costs and earlier.is_file():       # measured for an earlier package of the same session, on the same prompts: the same constants
        costs = {k: v for k, v in json.loads(earlier.read_bytes()).items() if k in needed(name)}
        atomic(path, costs)
    for key in needed(name):
        if key in costs:
            continue
        engine, state, rows = make(replace(CONSTANTS[key], stop="cost"), eos, q.config.vocab_size, documents, extras), Handoff(mode="cost"), []
        for pid, _, prompt in prompts:
            r = run(q, p, prompt, engine, eos, limit, state)
            rows.append(dict(id=pid, tokens=len(r["tokens"]), empty=sum(not c[1] for c in r["calls"]), **{k: r["counts"][k] for k in ("draft_forwards", "rounds", "draft_ms", "verify_ms")}))
        total = {k: sum(r[k] for r in rows[SKIP:]) for k in rows[0] if k != "id"}
        costs[key] = dict(q_ms=total["draft_ms"] / total["draft_forwards"], rate=total["tokens"] / (total["draft_ms"] + total["verify_ms"]),
                          p_ms=total["verify_ms"] / total["rounds"], empty_share=total["empty"] / total["draft_forwards"], prompts=len(rows) - SKIP, log=rows)
        c = costs[key]
        print(f"Constants, {key}: {c['q_ms']:.2f} ms per drafter call, {c['p_ms']:.1f} ms per target call, {1000*c['rate']:.2f} tokens per second, one call is worth {c['q_ms']*c['rate']:.2f} tokens", flush=True)
        atomic(path, costs)
    if name == "A":
        costs["nomem_s13"] = NOMEM_S13
        atomic(path, costs)
    return json.loads(path.read_bytes())


def recorded(arm):
    """package E: the log of the run that `arm` comes from (sessions 16 and 17): rounds of every prompt, and the constants it had"""
    session, name = dict(M5=(16, "M"), N4=(17, "N"))[arm]
    with ZipFile(ROOT/f"experiments/mimir_session{session}/mimir_session{session}.zip") as z:
        rows = [json.loads(z.read(n)) for n in sorted(z.namelist()) if n.startswith(f"{name}/")]
        costs = json.loads(z.read(f"costs_{name}.json"))
    return [(r["id"], len(r["runs"][arm]["rounds"])) for r in rows], {k: {x: y for x, y in v.items() if x != "log"} for k, v in costs.items() if k == ARMS["E"][arm].costs}


def fitted(ms):
    """c_k by `shape` from the measured ones: the decoder that is there already (without new sources, or with the store) as measured, the others on a + b [store] + g (other sources), g >= 0"""
    import numpy as np
    given = [k for k in ("none", "full") if k in ms]
    kinds = [k for k in ms if k not in given]
    x, y = np.array([[1., k[0] == "s", int(k[1])] for k in kinds]), np.array([ms[k] for k in kinds])
    w = np.linalg.lstsq(x, y, rcond=None)[0]
    if w[2] < 0:
        w = np.append(np.linalg.lstsq(x[:, :2], y, rcond=None)[0], 0.)
    return {k: round(ms[k], 4) for k in given} | {k: round(float(v), 4) for k, v in zip(kinds, x @ w)}


def measure_prices(out, name, prompts, documents, extras, eos, q, p, limit, costs):
    """prices_<pack>.json: ms of a drafter call of a policy that runs alone, by the sources it reads, then fixed for the package. The first kind is
    measured once more at the end (`again`), which shows how far the clock drifted."""
    from benchmark_online_corpus import atomic
    from mimir_engine import run
    kind = next((c.prices for c in ARMS[name].values() if c.prices), None)
    path = out/f"prices_{name}.json"
    earlier = out/f"prices_{BORROW.get(name)}.json"
    if kind and not path.is_file() and earlier.is_file():
        atomic(path, json.loads(earlier.read_bytes()))
    if kind is None or path.is_file():
        return json.loads(path.read_bytes()) if kind else None
    constants = next(c.costs for c in (ARMS[name][a] for a in ("P2", "U2", "P3", "Q2") if a in ARMS[name]))
    policies = {shape(x): x for x in (BARE, *((FULL,) if name in "VQ" else ()), *(learned(s, NEW[kind][:n]) for s in (True, False) for n in range(5) if s or n))}
    found = {}
    for key, policy in (*policies.items(), ("again", BARE)):
        cfg = scenario12(policy, costs=constants)
        engine, state, rows = make(cfg, eos, q.config.vocab_size, documents, extras), stop_rule(cfg, costs), []
        for pid, _, prompt in prompts:
            counts = run(q, p, prompt, engine, eos, limit, state)["counts"]
            rows.append([counts["draft_ms"], counts["draft_forwards"]])
        ms, calls = (sum(r[i] for r in rows[SKIP:]) for i in (0, 1))
        found[key] = dict(policy=policy, ms=ms / calls, calls=calls, log=rows)
        del engine
    measured = {k: v["ms"] for k, v in found.items() if k != "again"}
    result = dict(kind=kind, fitted=fitted(measured), measured={k: round(v, 4) for k, v in measured.items()}, again=round(found["again"]["ms"], 4), prompts=len(prompts) - SKIP, log=found)
    atomic(path, result)
    print(f"Time of a drafter call by sources, ms: measured {result['measured']}, fitted {result['fitted']}; without new sources once more {result['again']}", flush=True)
    return result


def time_replays(out, prompts, documents, eos, vocab, prices):
    """replay_P.json: the replays of P4 after each draft, on its finished rounds and with the GPU idle, by one thread and by two (ms per round).
    Whatever the number of threads, the counts must be those of the log."""
    import ctypes as C
    from benchmark_online_corpus import atomic
    from frontier_e2e_core import DRAFT
    from mimir_engine import ints
    path = out/"replay_P.json"
    if path.is_file():
        return
    cfg, ms = ARMS["P"]["P4"], {}
    rows = [json.loads((out/f"P/{i:03d}.json").read_bytes()) for i in range(min(TIMED, len(prompts)))]
    for threads in (1, THREADS):
        engine, times = make(replace(cfg, replay_threads=threads), eos, vocab, documents, prices=prices), []
        for (pid, _, prompt), row in zip(prompts, rows):
            run = row["runs"]["P4"]
            assert row["id"] == pid
            engine.start(prompt)
            for r in run["rounds"]:
                draft, done = ints(r["draft"]), {engine.guide, r["policy"]}
                calls, empty = (C.c_int * engine.K)(*[0 if k in done else -1 for k in range(engine.K)]), (C.c_int * engine.K)()
                room = min(DRAFT, LIMIT - r["offset"])
                times.append(round(engine.lib.ms_replay(engine.h, draft, len(draft), room, calls, empty), 3))
                rest = (C.c_int * engine.K)(*[-1 if k in done else calls[k] for k in range(engine.K)])      # the two that the decoder had already counted
                engine.lib.ms_replay(engine.h, draft, len(draft), room, rest, empty)
                assert list(rest) == r["V"], "the replayed calls differ from the logged ones"
                engine.observe(r["draft"], r["main_accepted"], r["emitted"])
            engine.finish(run["tokens"])
        ms[threads] = times
        del engine
    atomic(path, dict(arm="P4", prompts=len(rows), policies=len(cfg.policies), ms=ms))
    print(f"Replay after a draft, {len(ms[1])} rounds, mean ms by threads: {({k: round(sum(v) / len(v), 2) for k, v in ms.items()})}", flush=True)


def choose_nodes(out, prompts, documents, eos, q, p, limit, costs):
    """package B: how many nodes the target checks beside the draft, chosen on prompts outside the holdout before it starts"""
    from benchmark_full_eval import arm_order
    from benchmark_online_corpus import atomic
    from mimir_engine import run
    path = out/"target_nodes.json"
    if path.is_file():
        return json.loads(path.read_bytes())["chosen"]
    cfgs = {str(n): replace(ARMS["B"]["B7"], target_nodes=n) for n in NODES}
    engines, states = {n: make(c, eos, q.config.vocab_size, documents) for n, c in cfgs.items()}, {n: stop_rule(c, costs) for n, c in cfgs.items()}
    log = []
    for i, (pid, _, prompt) in enumerate(prompts):
        runs = {n: run(q, p, prompt, engines[n], eos, limit, states[n]) for n in arm_order(i, list(cfgs), balanced=True)}
        log.append(dict(id=pid) | {n: [len(r["tokens"]), r["counts"]["wall_ms"]] for n, r in runs.items()})
    ms = {n: sum(r[n][1] for r in log) / sum(r[n][0] for r in log) for n in cfgs}
    best, usual = min(ms, key=ms.get), str(NODES[0])
    chosen = int(best if ms[best] < (1 - MARGIN) * ms[usual] else usual)
    atomic(path, dict(chosen=chosen, ms_per_token=ms, log=log))
    print(f"Nodes for the target: {chosen}; ms per token {({n: round(v, 2) for n, v in ms.items()})}", flush=True)
    return chosen


def arms(name, nodes=None):
    if name in AGAIN:
        return {a: replace(c, draw_seed=AGAIN.index(name) + 1) for a, c in ARMS["O"].items()}
    return {a: replace(c, target_nodes=nodes) if nodes and c.target_nodes else c for a, c in ARMS[name].items()}


def shuffled(prompts, order):
    """the prompts in order 0 (as they are), 1, 2 or 3"""
    prompts = list(prompts)
    if order:
        Random(f"order:{order}").shuffle(prompts)
    return prompts


def probes(path, cfg, lengths, count, prompts, documents, eos, q, p, limit, costs, seed=16):
    """probes_*.json: in rounds drawn at random from an untimed run of `cfg`, every policy writes the draft from one and the same state. Beside its
    calls stands V, what the replay of the draft that the decoder then wrote counted for it (the quantity e of the paper's Proposition A.20).
    `lengths`: (id, rounds) of every prompt in a finished run of the same decoder; a drawn round that this run does not reach is left out."""
    from benchmark_online_corpus import atomic
    from frontier_e2e_core import draft_round
    from mimir_engine import run
    if path.is_file():
        return
    assert [i for i, _ in lengths] == [i for i, _, _ in prompts]
    every = [(i, t) for i, (_, n) in enumerate(lengths) for t in range(n)]
    chosen = set(Random(seed).sample(every, min(count, len(every))))
    engine, state = make(cfg, eos, q.config.vocab_size, documents), stop_rule(cfg, costs)
    rows, counts = [], Counter()
    for i, (pid, _, prompt) in enumerate(prompts):
        found = {}

        def probe(t, cache, prefix, horizon, i=i, found=found):
            if (i, t) not in chosen:
                return
            engine.choose_guide()       # the draw of this round comes later and finds the same one
            base, calls, drafts = cache.get_seq_length(), [], []
            for k in range(engine.K):
                rule = copy.copy(state)
                rule.w, before = list(state.w), counts["draft_forwards"]
                engine.draft_with(k, horizon, rule)
                draft, *_ = draft_round(q, cache, prefix, horizon, eos, None, "", cfg.routing, engine, counts, rule, None, None, False, cfg.width)
                engine.undo()
                cache.crop(base)
                calls.append(counts["draft_forwards"] - before)
                drafts.append(list(draft))
            found[t] = calls, drafts
        r = run(q, p, prompt, engine, eos, limit, state, probe)
        for t, (calls, drafts) in found.items():
            x = r["rounds"][t]
            rows.append(dict(id=pid, round=t, policy=x["policy"], calls=calls, V=x["V"], draft=list(x["draft"]), same_draft=[d == list(x["draft"]) for d in drafts], length=[len(d) for d in drafts]) | (dict(guide=x["guide"]) if "guide" in x else {}))
    atomic(path, dict(policies=cfg.policies, asked=len(chosen), moving=cfg.moving, rounds=rows))
    gap = [abs(a - b) for r in rows for a, b in zip(r["calls"], r["V"])]
    print(f"Replay against real drafts ({path.stem}): {len(rows)} rounds, {sum(g > 0 for g in gap)}/{len(gap)} counts differ, largest difference {max(gap, default=0)}", flush=True)


def same_whatever_is_drawn(out, prompts, documents, eos, q, p, limit, costs):
    """seeds_N.json: N7 with three seeds of the draw, untimed. Drafts, outputs, V and guides should not depend on the seed; in FP16 a near tie
    may still fall the other way, since the drafted tree differs. Kept: the first difference of each prompt, and for the first of all its logits.
    Then a new decoder is brought to the same state from the log alone, which must give every logged V and guide (as on a resume)."""
    from benchmark_online_corpus import atomic
    from mimir_engine import run
    from mimir_session import compare, draft_difference
    path = out/"seeds_N.json"
    if path.is_file():
        return
    from frontier_e2e_core import DRAFT
    runs, cfg = {}, ARMS["N"]["N7"]
    for s in SEEDS:
        one = replace(cfg, draw_seed=s)
        engine, state = make(one, eos, q.config.vocab_size, documents), stop_rule(one, costs)
        runs[s] = [run(q, p, prompt, engine, eos, limit, state) for _, _, prompt in prompts]
        if s == SEEDS[0]:
            rebuilt = make(one, eos, q.config.vocab_size, documents)
            for (_, _, prompt), r in zip(prompts, runs[s]):
                rebuilt.replay(prompt, r, DRAFT, limit)             # asserts every V and guide
            assert rebuilt.weights() == engine.weights() and rebuilt.means == state.ybars, "the state rebuilt from the log differs"
            del rebuilt
        del engine
    base, found = runs[SEEDS[0]], {}
    for s in SEEDS[1:]:
        parted, same, rounds = [], 0, 0
        for (pid, _, prompt), a, b in zip(prompts, base, runs[s]):
            at = draft_difference(a, b)
            if at is not None:
                parted.append(dict(id=pid, at=at if isinstance(at, str) else list(at)))
                if len(parted) == 1:
                    outputs, drafts = compare(prompt, dict(a=a, b=b), a["tokens"], "a", q, p)
                    parted[0] |= dict(draft=drafts.get("b"), output=outputs.get("b"))
            other = {x["offset"]: x for x in b["rounds"]}
            for x in a["rounds"]:
                y = other.get(x["offset"])
                rounds, same = rounds + 1, same + (y is not None and (x["draft"], x["emitted"], x["V"], x["guide"]) == (y["draft"], y["emitted"], y["V"], y["guide"]))
        found[s] = dict(rounds=rounds, same=same, prompts_that_part=parted)
    atomic(path, dict(arm="N7", seeds=SEEDS, prompts=[i for i, _, _ in prompts], against_first=found, guides={s: [[x["guide"] for x in r["rounds"]] for r in rs] for s, rs in runs.items()},
                      policies={s: [[x["policy"] for x in r["rounds"]] for r in rs] for s, rs in runs.items()}))
    print(f"N7 with seeds {SEEDS}: rounds equal to the first seed {({s: (v['same'], v['rounds']) for s, v in found.items()})}; the log alone gives the same V and guides", flush=True)


def texts(out, name, folder):
    """texts_<pack>.json: every output as text, to be graded"""
    from benchmark_online_corpus import atomic
    from transformers import AutoTokenizer
    if not (out/f"texts_{name}.json").is_file():
        rows, tokenizer = [json.loads(f.read_bytes()) for f in sorted((out/name).glob("*.json"))], AutoTokenizer.from_pretrained(folder)
        atomic(out/f"texts_{name}.json", {r["id"]: {a: tokenizer.decode(x["tokens"], skip_special_tokens=True) for a, x in r["runs"].items()} for r in rows})


def quality(out, prompts, folder, p, eos):
    """texts_D.json and divergence_D.json, from the finished rows of package D"""
    from benchmark_online_corpus import atomic
    from mimir_quality import divergences
    rows = [json.loads(f.read_bytes()) for f in sorted((out/"D").glob("*.json"))]
    texts(out, "D", folder)
    if not (out/"divergence_D.json").is_file():
        asked = {i: t for i, _, t in prompts}
        places = [dict(id=r["id"], arm=a, position=d["position"], reference_token=d["reference_token"], other_token=d["other_token"], prefix=list(asked[r["id"]]) + r["runs"][TARGET]["tokens"][:d["position"]])
                  for r in rows for a, d in r["outputs"].items() if "reference_token" in d]
        atomic(out/"divergence_D.json", divergences(p, folder, places))
        print(f"FP32: {len(places)} places where an output leaves the target's", flush=True)


def experiment(out, name, prompts, documents, extras, eos, q, p, limit, left, costs, nodes=None, suffix_build=None, targets=None, prices=None):
    public = None
    if name in PUBLIC:
        from mimir_session5 import Public, seeds
        public = Public(PUBLIC[name], documents, seeds("llama" if name in LLAMA else "holdout"), p.config.vocab_size, suffix_build)
    if name == "E":
        for arm, cfg in ARMS[name].items():
            if not (out/f"probes_E_{arm}.json").is_file() and left() < 3600 * PROBE_HOURS:
                return False
            probes(out/f"probes_E_{arm}.json", cfg, recorded(arm)[0], PROBES_E, prompts, documents, eos, q, p, limit, costs)
        return True
    if name == "O":
        return all(experiment(out, o, shuffled(prompts, k), documents, extras, eos, q, p, limit, left, costs, targets=targets) for k, o in enumerate(AGAIN, 1))
    if name == "R":
        finished = [json.loads((out/f"M/{i:03d}.json").read_bytes()) for i in range(len(prompts))]      # the same decoder on the same prompts
        probes(out/"probes_R.json", replace(ARMS["R"]["S1"], draw_seed=0), [(r["id"], len(r["runs"]["M5"]["rounds"])) for r in finished], PROBES, prompts, documents, eos, q, p, limit, costs)
        return all(experiment(out, o, shuffled(prompts, k), documents, extras, eos, q, p, limit, left, costs, targets=targets) for k, o in enumerate(ORDERS))
    pack_name = "R" if name in ORDERS else "O" if name in AGAIN else name
    return phase(out, name, prompts, arms(name if name in AGAIN else pack_name, nodes), lambda cfg: make(cfg, eos, q.config.vocab_size, documents, extras, prices), q, p, eos, limit, left, archive=archive(pack_name), recycling=name == "T",
                 fatal=True, public=public, targets=targets, base_arm=None, same_drafts=SAME[pack_name], rule=lambda cfg: stop_rule(cfg, costs)) is not None


def archive(name):
    return f"mimir_session{SESSION[name]}.zip"


PROBE = {"store": ("L", "select"), "store+4 useless": ("M", "M5"), "store+4 unrelated": ("M", "M7")}


def memory(kind):
    """One MimirDraft decoder in a process of its own: host memory in MiB (peak, and what the decoder holds) and the time to index each source"""
    def status(field):
        return int(next(line for line in open("/proc/self/status") if line.startswith(field)).split()[1]) / 1024
    _, _, _, documents, extras, eos, _ = workload("M")
    import mimir_engine
    mimir_engine.library()
    pack_name, arm = PROBE[kind]
    cfg, extras = ARMS[pack_name][arm], extras if "unrelated" in kind else ()
    before, spent = status("VmRSS"), {}
    decoder = make(cfg, eos, 151936, [], [[]] * len(extras))

    def index(label, texts, add):
        began = perf_counter()
        for t in texts:
            add(mimir_engine.ints(t), len(t))
        spent[label] = round(1000 * (perf_counter() - began))
    lib, h = decoder.lib, decoder.h
    index("store", documents, lambda t, n: lib.ms_add(h, t, n))
    if cfg.noise:
        index("4 useless sources", documents, lambda t, n: lib.ms_add_noise(h, t, n))
    for k, texts in enumerate(extras):
        index(UNRELATED[k], texts, lambda t, n, k=k: lib.ms_add_extra(h, k, t, n))
    decoder.start([1, 2, 3])
    print(json.dumps(dict(kind=kind, held_mib=round(status("VmRSS") - before), peak_mib=round(status("VmHWM")), before_mib=round(before), index_ms=spent, cpu_threads=1)))

def main():
    started = perf_counter()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--revision")
    parser.add_argument("--pack", choices=("access", *SESSION))
    parser.add_argument("--hours", type=float, default=11.)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--memory", choices=tuple(PROBE), help="only measure one decoder: host memory and indexing time")
    args = parser.parse_args()
    if args.memory:
        return memory(args.memory)
    if args.pack == "access":
        from mimir_session2 import access
        *_, eos, models = workload("L")
        return access(dict(llama=(models, eos)))
    import tempfile
    import torch
    import transformers
    from huggingface_hub import snapshot_download
    from threadpoolctl import threadpool_limits
    from benchmark_full_eval import RunState, make_infer
    from benchmark_online_corpus import atomic, canonical
    from suffix_lab.runtime import load_model, load_target
    import device_profile
    from machine_info import machine
    from mimir_engine import library, run
    from model_families import FAMILIES

    name, out, suffix_build = args.pack, args.output, Path(tempfile.gettempdir())/"mimir_suffix_build"
    out.mkdir(parents=True, exist_ok=True)
    if args.resume:
        restore(out, args.resume, [x for n in SESSION if SESSION[n] == SESSION[name] for x in (n, f"costs_{n}.json", f"manifest_{n}.json")] + ["state", "target_nodes.json", "memory.json", "texts_D.json", "texts_N.json", "texts_P.json", "texts_U.json", "divergence_D.json", "probes_R.json", "seeds_N.json", "replay_P.json", *(f"prices_{n}.json" for n in "PUVQ"), *(f"texts_{n}.json" for n in "VQI"),
                                   *(f"probes_E_{a}.json" for a in ARMS["E"]), *(ORDERS if SESSION[name] == SESSION["R"] else AGAIN if SESSION[name] == SESSION["O"] else ())])
    devices = device_profile.check(torch)
    library()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    prompts, outside, spare_store, documents, extras, eos, models = workload(name)
    limit = LIMITS.get(name, LIMIT)
    if name in ("A", "M") and not (out/"memory.json").is_file():
        rows = [json.loads(subprocess.run([sys.executable, __file__, "--memory", kind], check=True, capture_output=True, text=True).stdout.splitlines()[-1]) for kind in PROBE]
        atomic(out/"memory.json", rows)
        print(f"One decoder, host memory and indexing: {rows}", flush=True)
    family = FAMILIES["llama" if name in LLAMA else "qwen"]
    paths = {n: snapshot_download(n, revision=models[n], allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"]) for n in (family["drafter"], family["target"])}
    q = load_model(paths[family["drafter"]], device_profile.drafter_device())
    p, _, _ = load_target(paths[family["target"]], dict(target_precision="fp16", target_gpu0_layers=family["eval_gpu0_layers"],
                                                        exclude_inter_gpu_transfer_time=False, single_device=device_profile.single()))
    manifest = json.loads(canonical(dict(
        protocol="mimir-packs-v1", session=SESSION[name], pack=name, revision=args.revision, models=models, limit=limit, prompts=[i for i, _, _ in prompts],
        calibration=[i for i, _, _ in outside[:CALIBRATION]], arms={**({} if name in RECORDED else {TARGET: None}), **({RECYCLING: None} if name == "T" else {}), **dict.fromkeys(PUBLIC.get(name, ())), **{a: asdict(c) for a, c in ARMS[name].items()}},
        sources=dict(enumerate(TRANSFORMS if name == "C" else UNRELATED if name in ("M", "U") else ())), draw_seed=1, noise_seed=1, order="Williams", attention=[q.config._attn_implementation, p.config._attn_implementation],
        devices=devices, torch=str(torch.__version__), transformers=transformers.__version__, cuda=torch.version.cuda, dtype="float16")))
    path = out/f"manifest_{name}.json"
    if path.is_file():
        old = json.loads(path.read_bytes())
        if {k: v for k, v in old.items() if k not in ("machine", "costs", "target_nodes", "prices")} != manifest:
            raise ValueError("The resumed results come from different code, prompts or hardware")

    def note(**more):
        atomic(path, manifest | dict(machine=machine()) | more)
        atomic(out/"manifest.json", dict(packs={n: json.loads((out/f"manifest_{n}.json").read_bytes()) for n in SESSION if (out/f"manifest_{n}.json").is_file()}))
    with torch.inference_mode(), threadpool_limits(limits=2):
        prompt = outside[0][2]          # untimed warm-up of every arm, on memories that are thrown away
        if name in PUBLIC:
            from mimir_session5 import Public, seeds
            first = seeds("llama" if name in LLAMA else "holdout")
            warm = Public(PUBLIC[name], documents[:first + 8], first, p.config.vocab_size, suffix_build)
            infer = make_infer(q, p, eos, 24, warm.state, measure=False, rest_mem=warm.rest)
        else:
            from related_baselines import TokenRecyclingProposer
            infer = make_infer(q, p, eos, 24, RunState(recycling=TokenRecyclingProposer(p.config.vocab_size)) if name == "T" else RunState(), measure=False)
        longest = max((t for _, _, t in prompts), key=len) if name == "T" else None        # must fit in memory before hours are spent
        for arm in (TARGET, *PUBLIC.get(name, ()), *((RECYCLING,) if name == "T" else ())):
            for asked in (prompt, longest) if longest else (prompt,):
                infer(asked, None, arm)
        guess = dict.fromkeys((*CONSTANTS, "nomem_s13"), dict(q_ms=37., rate=.03, p_ms=80.))
        some = dict.fromkeys(("none", "full", *(f"{s}{n}" for s in "s-" for n in range(5))), 37.)
        for cfg in ARMS[name].values():
            for asked in (prompt, longest) if longest else (prompt,):
                run(q, p, asked, make(cfg, eos, q.config.vocab_size, documents[:16], [x[:16] for x in extras], some), eos, 24, stop_rule(cfg, guess))
        if name == "E":         # the decoders of sessions 16 and 17 with the constants that they had there
            costs = recorded("M5")[1] | recorded("N4")[1]
            atomic(out/"costs_E.json", costs)
        else:
            costs = calibrate(out, name, outside[:CALIBRATION], spare_store, extras, eos, q, p, LIMIT)
        nodes = choose_nodes(out, outside[CALIBRATION:CALIBRATION + CHOICE_PROMPTS], documents, eos, q, p, LIMIT, costs) if name == "B" else None
        prices = measure_prices(out, name, outside[:CALIBRATION], documents, extras, eos, q, p, LIMIT, costs)
        note(costs={k: {x: y for x, y in v.items() if x != "log"} for k, v in costs.items()}, target_nodes=nodes, **(dict(prices={k: v for k, v in prices.items() if k != "log"}) if prices else {}))
        if name == "N":
            same_whatever_is_drawn(out, outside[CALIBRATION:CALIBRATION + SEEDED], documents, eos, q, p, LIMIT, costs)
        print(f"Package {name}: ready after {(perf_counter()-started)/60:.1f} min", flush=True)
        finished = experiment(out, name, prompts, documents, extras, eos, q, p, limit, lambda: args.hours*3600 - (perf_counter()-started), costs, nodes, suffix_build,
                              known_targets() if name in RECORDED else None, prices["fitted"] if prices else None)
        if name == "D" and finished:
            quality(out, prompts, paths[family["target"]], p, eos)
        if name == "P" and finished:
            time_replays(out, prompts, documents, eos, q.config.vocab_size, prices["fitted"])
        if name in "NPUVQI" and finished:
            texts(out, name, paths[family["target"]])
    atomic(out/f"status_{name}.json", dict(finished=finished))
    pack(out, archive(name))
    print(f"Package {name} {'finished' if finished else 'paused'}: {out/archive(name)}", flush=True)
    if not finished:
        sys.exit(3)


if __name__ == "__main__":
    main()
