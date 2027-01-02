"""Sessions 19 to 21 (scenario 13, what was added on 2/1/2027 and packages C, D, E): one policy under another one's guide, repetitions, replay against
real drafts with a guide that moves, Spec-Bench as one stream."""
from dataclasses import replace
from itertools import combinations
import json
from pathlib import Path
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src"), str(ROOT/"tests")]

import frontier_e2e_core as F  # noqa: E402
import mimir_packs as K  # noqa: E402
import mimir_score11 as S  # noqa: E402
import mimir_selection as L  # noqa: E402
import mimir_session as X  # noqa: E402
from test_mimir import EOS, LIMIT, one_thread, setting  # noqa: E402,F401
from test_mimir11 import PRICES, SPEED, asked, decode, drafts, fake, program  # noqa: E402
from test_mimir6 import EASY  # noqa: E402

A, MS = K.ARMS, PRICES["fitted"]


@pytest.fixture(autouse=True)
def easy(monkeypatch):
    monkeypatch.setattr(F, "HAZARD_PRIOR", EASY)


def rounds(runs):
    return [r for x in runs for r in x["rounds"]]


def test_the_arms_are_those_of_the_script():
    V, Q, T, J = A["V"], A["Q"], A["T"], A["I"]
    every = "mimirx:hsrdn"
    assert list(V) == ["P1", "P3", "P4", "P10", "P11"] and all(V[a] == A["P"][a] for a in ("P1", "P3", "P4")) and V["P10"] != A["P"]["P10"]
    assert V["P10"].policies == V["P11"].policies == ("tuned:hrd", every) and V["P10"].always == every and replace(V["P10"], always="") == V["P11"]
    assert list(Q) == [f"Q{k}" for k in range(1, 6)] and Q["Q1"].policies == ("tuned:hsrd",) and Q["Q2"].policies == Q["Q3"].policies == ("tuned:hsrd", every) and replace(Q["Q2"], always="") == Q["Q3"] and Q["Q5"] == A["P"]["P2"]
    assert Q["Q4"].policies[0] == "tuned:hsrd" and {frozenset(x.split(":")[1]) - set("hsrd") for x in Q["Q4"].policies[1:]} == {frozenset(c) for n in range(1, 5) for c in combinations("wxyz", n)} and len(Q["Q4"].policies) == 16
    assert Q["Q4"].prices == "useless" and [K.shape(x) for x in Q["Q4"].policies][:2] == ["full", "s1"]
    for pack, guide in (("V", "tuned:hrd"), ("Q", "tuned:hsrd")):        # one guide, one pair of constants, the same branches for the target; only Q5 is its own guide
        same = [c for a, c in A[pack].items() if a != "Q5"]
        assert {(c.guide, c.costs, c.text_rate, c.means, c.moving, c.target_nodes, c.width, c.routing) for c in same} == {(guide, "scored_noisy", True, True, False, 0, 64, "roots")}
    assert {o: {c.draw_seed for c in K.arms(o).values()} for o in K.AGAIN} == {"O1": {1}, "O2": {2}, "O3": {3}} and all(S.ARMS[o] == K.arms(o) and list(K.arms(o)) == ["P1", "P3", "P10", "P11"] for o in K.AGAIN)
    first = K.workload("O")[0]
    orders = [K.shuffled(first, k) for k in (1, 2, 3)]
    assert len({tuple(i for i, _, _ in o) for o in (first, *orders)}) == 4 and all(sorted(o) == sorted(first) for o in orders)
    assert A["E"] == {"M5": A["M"]["M5"], "N4": A["N"]["N4"]} and A["E"]["N4"].moving and not A["E"]["M5"].moving
    assert [T[f"T{k}"].policies for k in (1, 2, 3)] == [("tuned:hrd",), ("tuned:hsrd",), ("mimirx:hsrd",)] and T["T4"].guide == "tuned:hrd" and replace(T["T4"], moving=True) == T["T5"] and {c.target_nodes for c in T.values()} == {32}
    assert not any(c.noise for c in T.values()) and {c.costs for c in T.values()} == {"scored_store"}
    assert A["I"] is A["J"] and {c.target_nodes for c in J.values()} == {32} and {a for a, c in J.items() if c.noise} == {"select_noisy", "moving_noisy", "tuned_noisy"} and {a for a, c in J.items() if c.stop == "cost"} == {"tuned_cost", "learned_cost"}
    assert J["select"] == A["N"]["N8"] and J["select"].guide == J["select_noisy"].guide == "tuned:hsrd" and set(J["select_noisy"].policies) == {*K.five("hsrd"), *K.five("hsrdn")} and replace(J["select_noisy"], moving=True) == J["moving_noisy"]
    assert (J["tuned_cost"].kind, J["learned_cost"].kind) == ("tuned", "mimirx")


@pytest.mark.parametrize("pack", ["V", "Q"])
def test_one_guide_ends_every_draft(setting, pack):  # noqa: F811
    """with one guide the drafts are those of the guide alone, also when another policy writes all of them; the log rebuilds the decoder"""
    group = K.SAME[pack][0]
    runs = {a: decode(A[pack][a], setting, prices=MS) for a in group}
    base = runs[group[0]]
    for a in group:
        e, state, out = runs[a]
        cfg = A[pack][a]
        assert drafts(out) == drafts(base[2]), a
        for r in rounds(out):
            assert r["V"][r["policy"]] == r["q_packets"] and r["guide"] == 0
        assert [r["V"][0] for r in rounds(out)] == [r["V"][0] for r in rounds(base[2])]
        new = K.make(cfg, EOS, 48, setting[4], prices=MS)
        for (_, _, prompt), x in zip(setting[2], out):
            new.replay(prompt, json.loads(json.dumps(x)), F.DRAFT, LIMIT)
        assert new.weights() == e.weights() and new.totals == e.totals and new.means == state.ybars
    always, two = (runs[a][2] for a in (("P10", "P11") if pack == "V" else ("Q2", "Q3")))
    assert {r["policy"] for r in rounds(always)} == {1} and {tuple(r["p"]) for r in rounds(always)} == {(0., 1.)} and {r["policy"] for r in rounds(two)} == {0, 1}
    assert [r["V"] for r in rounds(always)] == [r["V"] for r in rounds(two)] and runs["P10" if pack == "V" else "Q2"][0].weights() == runs["P11" if pack == "V" else "Q3"][0].weights()
    assert all(r["q_packets"] == r["V"][1] for r in rounds(always)) and sum(x["counts"]["draft_forwards"] for x in always) == sum(r["V"][1] for r in rounds(two))
    name = "P10" if pack == "V" else "Q2"
    s = S.draw([dict(runs={name: x}) for x in always], name, A[pack][name])
    assert s["probabilities_differ"] == 0 and s["bound_pct"] is None and s["drawn_share"][A[pack][name].always] == 1


def test_the_policy_alone_ends_its_drafts_elsewhere(setting):  # noqa: F811
    """what P10 and Q2 remove from the comparison with P2 and Q5: the policy's own ends"""
    alone, guided = decode(A["P"]["P2"], setting), decode(A["V"]["P10"], setting)
    assert alone[2][0]["tokens"] == guided[2][0]["tokens"] and drafts(alone[2]) != drafts(guided[2])


@pytest.mark.parametrize("arm", ["M5", "N4"])
def test_real_drafts_from_one_state(setting, tmp_path, arm):  # noqa: F811
    """package E: the probes leave the run as it was, and on this model a replayed count is a real one, also where the guide changes"""
    q, p, prompts, gold, documents = setting
    cfg = A["E"][arm]
    from test_mimir11 import GUESS
    e, state, out = decode(cfg, setting)
    lengths = [(i, len(r["rounds"])) for (i, _, _), r in zip(prompts, out)]
    with torch.inference_mode():
        K.probes(tmp_path/"x.json", cfg, [(i, n + 2) for i, n in lengths], 10_000, prompts, documents, EOS, q, p, LIMIT, GUESS)
    x = json.loads((tmp_path/"x.json").read_text())
    assert len(x["rounds"]) == sum(n for _, n in lengths) == x["asked"] - 2 * len(prompts) and x["moving"] == (arm == "N4")
    logged = [(i, t, r) for (i, _, _), o in zip(prompts, out) for t, r in enumerate(o["rounds"])]
    for got, (i, t, r) in zip(x["rounds"], logged, strict=True):
        assert (got["id"], got["round"], got["draft"], got["V"], got["policy"]) == (i, t, list(r["draft"]), r["V"], r["policy"])         # as without probes
        assert all(got["same_draft"]) and got["calls"] == got["V"] and (arm == "M5" or got["guide"] == r["guide"])
    found = S.replays(tmp_path, "x.json")
    assert found["drawn_policy_equal"] and not any(v["differ"] for v in found["policies"].values()) and (found["guides_seen"] > 1) == (arm == "N4")
    assert S.probe_verdicts({arm: found | dict(asked=found["rounds"])}) == {dict(M5="P317", N4="P318")[arm]: True} and not any(S.probe_verdicts({arm: found | dict(asked=10 * found["rounds"])}).values())


def test_the_recorded_runs_of_package_e():
    for arm, key in (("M5", "bare"), ("N4", "scored_noisy")):
        lengths, costs = K.recorded(arm)
        assert [i for i, _ in lengths] == [i for i, _, _ in K.workload("E")[0]] and sum(n for _, n in lengths) > 7000 and set(costs) == {key} and {"q_ms", "p_ms", "rate"} <= set(costs[key])


def test_package_q_takes_what_package_v_measured(setting, tmp_path, monkeypatch):  # noqa: F811
    go, (_, _, prompts, gold, _) = program(setting, tmp_path, monkeypatch, "Q"), setting
    with torch.inference_mode():
        go("one", pack="V")
        go("one", pack="Q")
        go("one", pack="O")
        for f in ("one/Q/005.json", "one/O2/004.json", "one/O2/005.json"):
            (tmp_path/f).unlink()
        for f in sorted((tmp_path/"one/O3").glob("*.json")):
            f.unlink()
        X.pack(tmp_path/"one", "mimir_session19.zip")
        go("two", "--resume", str(tmp_path/"one/mimir_session19.zip"), pack="V")        # the first process of a session restores everything
        go("two", pack="Q")
        go("two", pack="O")
    for kind in ("costs", "prices"):
        v, w = (json.loads((tmp_path/f"two/{kind}_{n}.json").read_text()) for n in "VQ")
        assert v == w
    assert json.loads((tmp_path/"two/costs_O.json").read_text()) == json.loads((tmp_path/"two/costs_V.json").read_text()) and {"none", "full", "s4", "-4"} <= set(json.loads((tmp_path/"two/prices_Q.json").read_text())["fitted"])
    rows = {n: [json.loads(f.read_bytes()) for f in sorted((tmp_path/"two"/n).glob("*.json"))] for n in ("V", "Q", *K.AGAIN)}
    assert all(len(r) == 6 and not any(x["outputs"] or x["drafts"] for x in r) for r in rows.values())
    assert len({tuple(r["id"] for r in rows[o]) for o in K.AGAIN}) == 3
    monkeypatch.setattr(S, "known_targets", lambda: gold)
    monkeypatch.setattr(sys, "argv", ["x", str(tmp_path/"two/mimir_session19.zip"), "--out", str(tmp_path/"scored")])
    S.main()
    s = json.loads((tmp_path/"scored/scores.json").read_text())
    assert set(s) == {"V", "Q", *K.AGAIN, "again"} and set(s["again"]["verdicts"]) == {"P315", "P316"} and s["again"]["verdicts"]["P316"]
    for n in ("V", "Q", *K.AGAIN):
        x = s[n]["result"]
        assert all(v["within_bound"] and not v["probabilities_differ"] for v in x["draws"].values()) and all(v["share"] == 1 for v in x["same_drafts"].values()) and all(v[0] == 0 for v in x["target_calls_pct"].values()) and x["mean_sd"]
    assert len(S.verdicts("Q", s["Q"]["result"])) == 7 and s["Q"]["result"]["draws"]["Q4"]["time"]["store_only"]["drawn"] > 0 and len(s["again"]["ratios"]["P3 / P10"]["each"]) == 3
    report = (tmp_path/"scored/report.md").read_text()
    assert "không rút" in report and "Ba lần lặp" in report and "None" not in report


def test_package_e_from_start_to_score(setting, tmp_path, monkeypatch):  # noqa: F811
    go, (_, _, prompts, gold, _) = program(setting, tmp_path, monkeypatch, "E"), setting
    from test_mimir11 import GUESS
    monkeypatch.setattr(K, "recorded", lambda arm: ([(i, 3) for i, _, _ in prompts], {A["E"][arm].costs: GUESS["bare"]}))
    with torch.inference_mode():
        with pytest.raises(SystemExit) as stop:
            go("one", "--hours", "1")            # too little time for either run
        assert stop.value.code == 3 and not list((tmp_path/"one").glob("probes_E_*"))
        go("one", "--hours", "3")
        go("one", "--hours", "1")                # both are there
        monkeypatch.setattr(K, "ARMS", K.ARMS | dict(V={a: A["V"][a] for a in ("P1", "P10")}))
        go("one", pack="O")
    assert json.loads((tmp_path/"one/status_E.json").read_text())["finished"]
    monkeypatch.setattr(S, "known_targets", lambda: gold)
    monkeypatch.setattr(sys, "argv", ["x", str(tmp_path/"one"), "--out", str(tmp_path/"scored")])
    S.main()
    s = json.loads((tmp_path/"scored/scores.json").read_text())["replay_E"]
    assert s["verdicts"] == {"P317": True, "P318": True} and s["M5"]["rounds"] == s["N4"]["rounds"] > 6 and "tham chiếu thay đổi)" in (tmp_path/"scored/report.md").read_text()


def test_the_requests_of_spec_bench(monkeypatch):
    """one stream of the 560 requests; other tokens than those of sessions 3 and 4 stop the run"""
    import mimir_session3
    found = K.spec_manifests()
    ids = [i for part in (1, 2) for i in found[part][0]]
    assert len(ids) == len(set(ids)) == 560 and len({i.split(":")[0] for i in ids}) == 480
    seen = []
    monkeypatch.setattr("huggingface_hub.snapshot_download", lambda *a, **k: seen.append(a) or "x")
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda *a, **k: type("T", (), dict(apply_chat_template=lambda self, m, **k: m[0]["content"], __call__=lambda self, t, **k: type("I", (), dict(input_ids=[len(t)]))()))())
    monkeypatch.setattr(mimir_session3, "spec_prompts", lambda encode, part: [(i, "mt", [1, 2]) for i in found[part][0]])
    with pytest.raises(AssertionError, match="differ from those"):
        K.workload("T")
    import hashlib
    monkeypatch.setattr(K, "spec_manifests", lambda: {part: (v[0], hashlib.sha256(json.dumps([[1, 2]] * 280).encode()).hexdigest()) for part, v in found.items()})
    prompts, outside, store, documents, more, eos, models = K.workload("T")
    assert [i for i, _, _ in prompts] == ids and len(store) == len(documents) == 3016 and len(outside) == 80 and not more and seen[0][0] == "Qwen/Qwen2.5-7B-Instruct"


def test_the_repetitions_are_one_sample_of_100_prompts():
    phases = {o: fake(o, dict(P3=1.074 + .004 * k)) for k, o in enumerate(K.AGAIN)}
    found = S.repeated(phases)
    x = found["P3 / P1"]
    assert [round(y[0], 3) for y in x["each"]] == [1.074, 1.078, 1.082] and x["mean"] == pytest.approx(1.078, abs=1e-3) and x["sd_between"] == pytest.approx(.004, abs=1e-4) and x["pooled"][0] == pytest.approx(1.078, abs=1e-3)
    gold = {i: [1] * 100 for i, _, _ in asked("O1")}
    parts = [S.score(o, phases[o], gold)["result"] for o in K.AGAIN]
    assert S.again_verdicts(found, parts) == dict(P315=True, P316=True)
    slow = S.repeated({o: fake(o, dict(P3=1.03)) for o in K.AGAIN})
    assert S.again_verdicts(slow, parts)["P315"] is False
    assert all(len(S.conditions(o, p)) == 2 and all(S.conditions(o, p).values()) for o, p in zip(K.AGAIN, parts))
    assert set(SPEED[K.AGAIN[0]]) == set(K.arms("O1"))


def test_spec_bench_is_drawn_by_question():
    rows = fake("T")
    units = S.Units(rows, "spec")
    assert len(rows) == 560 and len(units.units) == 480
    s = S.score("T", rows, {r["id"]: [1] * 100 for r in rows})
    assert set(s["result"]["ratios"]) == {"all", "mt", "translation", "summarization", "qa", "math_reasoning", "rag"} and all(s["verdicts"].values())


def test_certain():
    assert L.certain(3, 1) == [0., 1., 0.]
