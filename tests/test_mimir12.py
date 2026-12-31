"""Scenario 12: the guide that changes, the means per policy, and what must stay the same whichever policy is drawn."""
from dataclasses import replace
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src"), str(ROOT/"tests")]

import frontier_e2e_core as F  # noqa: E402
import mimir_packs as K  # noqa: E402
import mimir_score11 as S  # noqa: E402
import mimir_selection as L  # noqa: E402
from test_mimir import EOS, LIMIT, one_thread, setting  # noqa: E402,F401
from test_mimir11 import decode, drafts  # noqa: E402
from test_mimir6 import EASY  # noqa: E402

N = K.ARMS["N"]


@pytest.fixture(autouse=True)
def easy(monkeypatch):
    monkeypatch.setattr(F, "HAZARD_PRIOR", EASY)


def rounds(runs):
    return [r for x in runs for r in x["rounds"]]


def test_the_arms_are_those_of_the_script():
    assert list(N) == [f"N{k}" for k in range(1, 11)] and N["N1"] == K.ARMS["M"]["M1"]
    assert N["N3"].policies == N["N4"].policies == N["N6"].policies == N["N7"].policies == K.ARMS["M"]["M5"].policies and N["N2"].policies == K.ARMS["M"]["M4"].policies
    assert N["N8"].policies == N["N9"].policies == K.ARMS["B"]["B11"].policies and N["N8"].guide == K.ARMS["B"]["B11"].guide == "tuned:hsrd"
    assert {a for a, c in N.items() if c.moving} == {"N4", "N7", "N9"} and {a for a, c in N.items() if c.target_nodes} == {"N5", "N6", "N7", "N8", "N9", "N10"}
    assert {(c.costs, c.text_rate, c.means) for a, c in N.items() if a != "N1"} == {("scored_noisy", True, True)} and K.WP == 32
    assert replace(N["N4"], moving=False) == N["N3"] and replace(N["N7"], moving=False) == N["N6"] and replace(N["N6"], target_nodes=0) == N["N3"] and replace(N["N9"], moving=False, guide=N["N8"].guide) == N["N8"]
    assert (N["N10"].policies, N["N10"].guide) == (("tuned:hrd",), N["N6"].guide)
    assert K.ARMS["G"]["moving32"] == N["N9"] and {k: K.ARMS["G"][k] for k in K.ARMS["L"]} == K.ARMS["L"]


def test_the_leader_and_the_means():
    assert L.leader([0, 0, 0]) == 0 and L.leader([5, 3, 3]) == 1 and L.leader([5, 4, 3]) == 2
    y = 2.
    for _ in range(3):
        y = .97 * y + .03 * 7 / 3
    assert L.settled([2., 4.], [3, 1], 7) == [y, .97 * 4 + .03 * 7]


@pytest.mark.parametrize("moving,fixed", [("N4", "N3"), ("N7", "N6")])
def test_a_guide_held_at_the_first_policy_is_the_fixed_guide(setting, monkeypatch, moving, fixed):  # noqa: F811
    monkeypatch.setattr(L, "leader", lambda totals: 0)
    (_, s, a), (_, t, b) = decode(N[moving], setting), decode(N[fixed], setting)
    assert drafts(a) == drafts(b) and s.ybars == t.ybars and s.rate == t.rate
    assert [(r["V"], r["guide"], r["policy"]) for r in rounds(a)] == [(r["V"], 0, r["policy"]) for r in rounds(b)]


@pytest.mark.parametrize("arm", ["N4", "N7", "N9"])
def test_nothing_depends_on_the_drawn_policy(setting, arm):  # noqa: F811
    runs = {s: decode(replace(N[arm], draw_seed=s), setting) for s in (1, 2, 3)}
    assert len({tuple(r["policy"] for r in rounds(x[2])) for x in runs.values()}) == 3            # the draws do differ
    first = runs[1]
    for e, state, out in runs.values():
        assert drafts(out) == drafts(first[2]) and state.ybars == first[1].ybars and state.rate == first[1].rate and e.weights() == first[0].weights()
        assert [(r["V"], r["guide"], r["nodes"] if N[arm].target_nodes else 0) for r in rounds(out)] == [(r["V"], r["guide"], r["nodes"] if N[arm].target_nodes else 0) for r in rounds(first[2])]
    totals, means, guides = [0] * first[0].K, [F.COST_PRIOR[2]] * first[0].K, []
    for r in rounds(first[2]):          # guides and means follow from the log
        assert r["guide"] == L.leader(totals) and r["V"][r["policy"]] == r["q_packets"] and r["ybar"] == pytest.approx(means, abs=1e-6)
        guides.append(r["guide"])
        totals, means = [a + b for a, b in zip(totals, r["V"])], L.settled(means, r["V"], len(r["draft"]))
    assert guides[0] == 0 and len(set(guides)) > 1 and means == first[1].ybars


@pytest.mark.parametrize("arm", ["N2", "N5", "N7", "N9"])
def test_the_log_alone_rebuilds_the_state(setting, arm):  # noqa: F811
    e, state, out = decode(N[arm], setting)
    new = K.make(N[arm], EOS, 48, setting[4])
    for (_, _, prompt), x in zip(setting[2], out):
        new.replay(prompt, json.loads(json.dumps(x)), F.DRAFT, LIMIT)
    assert new.weights() == e.weights() and new.totals == e.totals and new.spread == e.spread and new.round == e.round and new.means == state.ybars
    copy = K.stop_rule(N[arm], dict(scored_noisy=dict(q_ms=30., rate=.02, p_ms=70.))).load(json.loads(json.dumps(state.state())))
    assert copy.ybars == state.ybars and copy.rate == state.rate and copy.mode == "reference"
    if N[arm].moving:
        bad = json.loads(json.dumps(out[0]))
        bad["rounds"][-1]["guide"] = 4 - bad["rounds"][-1]["guide"]
        with pytest.raises(AssertionError):
            K.make(N[arm], EOS, 48, setting[4]).replay(setting[2][0][2], bad, F.DRAFT, LIMIT)


def test_the_guide_alone_drafts_like_the_selection(setting):  # noqa: F811
    assert drafts(decode(N["N10"], setting)[2]) == drafts(decode(N["N6"], setting)[2])


def test_the_scorer_recomputes_guides(setting):  # noqa: F811
    e, _, out = decode(N["N7"], setting)
    rows = [dict(runs=dict(N7=x)) for x in out]
    g = S.guides(rows, "N7", N["N7"])
    assert g["differ_from_log"] == 0 and sum(g["rounds"].values()) == len(rounds(out)) and g["changes"] >= 1
    rounds(out)[3]["guide"] = 5 - rounds(out)[3]["guide"]
    assert S.guides(rows, "N7", N["N7"])["differ_from_log"] == 1
    n = S.nodes(rows, "N7")
    assert 0 < n["per_round"] <= 32 and n["tokens_accepted_per_100"] >= 0
