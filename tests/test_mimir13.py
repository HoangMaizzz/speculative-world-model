"""Scenario 13: subsets of the sources, the draw on time with one price per policy, a replay in several threads."""
from dataclasses import replace
from itertools import combinations
import ctypes as C
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src"), str(ROOT/"tests")]

import frontier_e2e_core as F  # noqa: E402
import mimir_engine as M  # noqa: E402
import mimir_packs as K  # noqa: E402
import mimir_score11 as S  # noqa: E402
import mimir_selection as L  # noqa: E402
from test_mimir import EOS, LIMIT, one_thread, setting  # noqa: E402,F401
from test_mimir11 import decode, drafts, extras  # noqa: E402
from test_mimir6 import EASY  # noqa: E402

P, U = K.ARMS["P"], K.ARMS["U"]
PRICES = {"none": 36.} | {f"{'s' if s else '-'}{n}": 36. + .4 * (s + n) for s in (0, 1) for n in range(5) if s or n}


@pytest.fixture(autouse=True)
def easy(monkeypatch):
    monkeypatch.setattr(F, "HAZARD_PRIOR", EASY)


def rounds(runs):
    return [r for x in runs for r in x["rounds"]]


def test_the_arms_are_those_of_the_script():
    N, old = K.ARMS["N"], K.ARMS["M"]
    assert list(P) == [f"P{k}" for k in range(1, 11)] and list(U) == [f"U{k}" for k in range(10)]
    for kind, letters in K.NEW.items():
        every = K.subsets(kind)
        assert {frozenset(set(x.split(":")[1]) - set("hrd")) for x in every} == {frozenset(c) for n in range(1, 6) for c in combinations("s" + letters, n)} and len(every) == 31
        assert every[0] == "mimirx:hsrd" and all(x.startswith("mimirx:h") and set("hrd") <= set(x.split(":")[1]) for x in every) and every[-1] == "mimirx:hsrd" + letters
    assert P["P4"].policies == P["P5"].policies == P["P8"].policies == P["P9"].policies == ("tuned:hrd", *K.subsets("useless"))
    assert {a for a, c in P.items() if c.moving} == {"P5", "P9"} and {a for a, c in P.items() if c.target_nodes == 32} == {"P6", "P7", "P8", "P9"} and {c.target_nodes for c in P.values()} == {0, 32}
    assert replace(P["P5"], moving=False) == P["P4"] and replace(P["P8"], target_nodes=0) == P["P4"] and replace(P["P9"], target_nodes=0) == P["P5"]
    assert P["P2"] == N["N2"] and replace(P["P3"], replay_threads=1) == N["N3"] and P["P6"] == N["N10"] and P["P7"] == N["N5"] and replace(P["P1"], target_nodes=32) == P["P6"]
    assert all(c.text_rate and c.means and c.costs == "scored_noisy" and c.width == 64 for c in P.values()) and {a for a, c in P.items() if c.prices} == {"P4", "P5", "P8", "P9"}
    assert U["U0"] == old["M1"] and replace(U["U3"], replay_threads=1) == old["M7"] and U["U7"].policies == ("tuned:hrd", "tuned:hsrd") and U["U9"].policies == ("tuned:hrd", "tuned:hrdn")
    assert U["U4"].policies == U["U3"].policies and U["U4"].moving and U["U5"].policies == ("tuned:hrd", *K.subsets("real")) and not U["U5"].text_rate and {c.guide for c in U.values() if len(c.policies) > 1} == {"tuned:hrd"}
    assert [U[a].policies for a in ("U1", "U2", "U6", "U8")] == [("tuned:hsrd0123",), ("mimirx:hsrd0123",), ("mimirx:hsrd",), ("mimirx:hrdn",)]
    assert [K.shape(x) for x in ("tuned:hrd", "mimirx:hsrd", "mimirx:hrdw", "mimirx:hsrdxz", "mimirx:hsrdn", "mimirx:hrd013")] == ["none", "s0", "-1", "s2", "s4", "-3"]


def test_the_price_of_a_call():
    assert L.widest(prices=(35.96, 36.4, 37.76)) == pytest.approx(568.2)           # the example of the script
    assert L.losses([2, 3], None, prices=(10., 20.)) == [20., 60.] and L.widest() == 15 and L.losses([2, 3], [0, 0]) == [2, 3]
    exact = K.fitted(PRICES)
    assert exact == pytest.approx(PRICES, abs=1e-3)
    upside = K.fitted({k: v if k == "none" else 40. - .1 * int(k[1]) for k, v in PRICES.items()})       # a clock that says more sources are faster
    assert upside["none"] == 36. and len({v for k, v in upside.items() if k[0] == "s"}) == 1 and len({v for k, v in upside.items() if k[0] == "-"}) == 1
    rng = np.random.default_rng(1)
    for _ in range(200):                # the bound of Corollary A.18
        c = rng.uniform(30, 40, 32)
        totals, spread, mean, reach = [0.] * 32, 0., 0., L.widest(prices=tuple(c))
        for _ in range(int(rng.integers(1, 150))):
            loss = L.losses(rng.integers(1, 17, 32), None, prices=tuple(c))
            assert max(loss) - min(loss) <= reach + 1e-9
            mean += float(np.dot(L.probabilities(totals, spread, reach), loss))
            totals, spread = [a + b for a, b in zip(totals, loss)], spread + (max(loss) - min(loss)) ** 2
        assert mean - min(totals) <= L.bound(32, spread, reach) + 1e-6


@pytest.mark.parametrize("arm", ["P4", "P9"])
def test_the_number_of_threads_changes_nothing(setting, arm):  # noqa: F811
    runs = [decode(replace(P[arm], replay_threads=t), setting, prices=PRICES) for t in (1, 2, 5)]
    for e, state, out in runs[1:]:
        assert drafts(out) == drafts(runs[0][2]) and e.weights() == runs[0][0].weights() and e.totals == runs[0][0].totals and state.ybars == runs[0][1].ybars
        assert [(r["V"], r["p"], r["policy"], r["guide"]) for r in rounds(out)] == [(r["V"], r["p"], r["policy"], r["guide"]) for r in rounds(runs[0][2])]


@pytest.mark.parametrize("arm", ["P4", "P5", "P9", "U5"])
def test_nothing_depends_on_the_drawn_policy_and_the_log_rebuilds_the_state(setting, arm):  # noqa: F811
    cfg = {**P, **U}[arm]
    more = (*extras(setting[4]), setting[4][:3]) if arm[0] == "U" else ()
    runs = [decode(replace(cfg, draw_seed=s), setting, more=more, prices=PRICES) for s in (1, 2)]
    (e, state, out), (e2, state2, out2) = runs
    assert [r["policy"] for r in rounds(out)] != [r["policy"] for r in rounds(out2)] and drafts(out) == drafts(out2) and e.weights() == e2.weights() and [r["V"] for r in rounds(out)] == [r["V"] for r in rounds(out2)]
    c, totals = [PRICES[K.shape(x)] for x in cfg.policies], [0.] * 32
    for r in rounds(out):
        assert r["V"][r["policy"]] == r["q_packets"] and (not cfg.means or r["guide"] == (L.leader(totals) if cfg.moving else 0))
        totals = [a + b * v for a, b, v in zip(totals, c, r["V"])]
    assert totals == e.totals and (not cfg.moving or len({r["guide"] for r in rounds(out)}) > 1)
    new = K.make(cfg, EOS, 48, setting[4], more, PRICES)
    for (_, _, prompt), x in zip(setting[2], out):
        new.replay(prompt, json.loads(json.dumps(x)), F.DRAFT, LIMIT)
    assert new.weights() == e.weights() and new.totals == e.totals and new.spread == e.spread and (not cfg.means or new.means == state.ybars)
    rows = [dict(runs={arm: x}) for x in out]
    for x in out:
        x["counts"].setdefault("draft_ms", 1.)
    prices = dict(fitted=PRICES)
    s = S.draw(rows, arm, cfg, S.priced(cfg, prices))
    assert s["probabilities_differ"] == 0 and s["within_bound"] and s["best_calls"] == round(min(totals), 1) and s["time"]["c_bar"] == round(16 * 38. - 36., 1)
    assert s["time"]["store_only"]["drawn"] == round(sum(cfg.policies[r["policy"]] == "mimirx:hsrd" for r in rounds(out)) / len(rounds(out)), 4)
    if cfg.means:
        assert S.guides(rows, arm, cfg, S.priced(cfg, prices))["differ_from_log"] == 0
    with pytest.raises(TypeError):
        K.make(cfg, EOS, 48, setting[4], more)            # never without prices


def test_a_subset_reads_its_sources_and_no_others(setting):  # noqa: F811
    """a policy beside 31 others needs the calls that it needs alone, whole sets equal the old names, and the sources are the four of "n" """
    _, _, prompts, gold, documents = setting

    def calls(policies):
        s = K.make(replace(K.lineup(*policies, guide=policies[0], costs="full"), noise=4), EOS, 48, documents)
        out = []
        for pid, _, prompt in prompts:
            s.start(prompt)
            for at in range(0, 40, 8):
                draft = gold[pid][at:at + 8]
                c = (C.c_int * s.K)(*[-1] * s.K)
                s.lib.ms_replay(s.h, M.ints(draft), len(draft), 16, c, (C.c_int * s.K)())
                out.append(list(c))
                s.observe(draft, len(draft), draft)
            s.finish(gold[pid])
        return np.array(out), s.weights()
    every = ("tuned:hrd", *K.subsets("useless"))
    both, _ = calls(every)
    for k in (1, 2, 5, 6, 17, 31):
        assert (calls((every[k],))[0][:, 0] == both[:, k]).all(), every[k]
    for a, b in (("mimirx:hsrdwxyz", "mimirx:hsrdn"), ("tuned:hsrdwxyz", "tuned:hsrdn"), ("mimirx:hrdwxyz", "mimirx:hrdn"), ("bucket:hsrdwxyz", "bucket:hsrdn")):
        (x, w), (y, v) = calls((a,)), calls((b,))
        assert (x == y).all() and w == v
    w = {k: calls((f"tuned:hrd{k}",))[0].sum() for k in "wxyz"}
    assert len({tuple(calls((f"mimirx:hrd{k}",))[1]) for k in "wxyz"}) == 4 and min(w.values()) > 0


def test_the_subsets_price_the_logged_drafts_of_session_17():
    """the decoder of the GPU run on real drafts: guide and the policy with all sources need the logged calls of arm N3 in every round"""
    prompts, _, _, documents, _, eos, _ = K.workload("P")
    with ZipFile(ROOT/"experiments/mimir_session17/mimir_session17.zip") as z:
        rows = [json.loads(z.read(f"N/{i:03d}.json")) for i in range(12)]
    engine, seen = K.make(P["P4"], eos, 151936, documents, prices=PRICES), 0
    for (pid, _, prompt), row in zip(prompts, rows):
        run = row["runs"]["N3"]
        assert row["id"] == pid
        engine.start(prompt)
        for r in run["rounds"]:
            c = (C.c_int * 32)(*[-1] * 32)
            engine.lib.ms_replay(engine.h, M.ints(r["draft"]), len(r["draft"]), min(16, 256 - r["offset"]), c, (C.c_int * 32)())
            assert (c[0], c[31]) == (r["V"][0], r["V"][5])
            engine.observe(r["draft"], r["main_accepted"], r["emitted"])
            seen += 1
        engine.finish(run["tokens"])
    assert seen > 300
