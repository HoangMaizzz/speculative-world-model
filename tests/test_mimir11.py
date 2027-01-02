"""Sessions 14 to 21: policies by source, the draw on time, nodes for the target, the text rate, each package from start to resume, scoring."""
import ctypes as C
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src"), str(ROOT/"tests")]

import frontier_e2e_core as F  # noqa: E402
import mimir_engine as M  # noqa: E402
import mimir_packs as K  # noqa: E402
import mimir_score11 as S  # noqa: E402
import mimir_selection as L  # noqa: E402
import mimir_session as X  # noqa: E402
from test_mimir import EOS, LIMIT, one_thread, setting  # noqa: E402,F401
from test_mimir6 import EASY  # noqa: E402

GUESS = dict.fromkeys((*K.CONSTANTS, "nomem_s13"), dict(q_ms=30., rate=.02, p_ms=70.))


def extras(documents):
    rng = np.random.default_rng(5)
    return tuple([rng.permutation(d).tolist() for d in documents[k::3]] for k in range(3))


def decode(cfg, setting, costs=GUESS, more=(), prices=None):  # noqa: F811
    q, p, prompts, gold, documents = setting
    e, state, out = K.make(cfg, EOS, 48, documents, more, prices), K.stop_rule(cfg, costs), []
    with torch.inference_mode():
        for pid, _, prompt in prompts:
            out.append(M.run(q, p, prompt, e, EOS, LIMIT, state))
            assert out[-1]["tokens"] == gold[pid]
    return e, state, out


def drafts(runs):
    return [[(r["draft"], r["emitted"]) for r in x["rounds"]] for x in runs]


def test_the_arms_are_those_of_the_script():
    assert {n: len(a) for n, a in K.ARMS.items()} == dict(A=10, L=6, B=11, C=9, M=8, D=1, R=3, N=10, G=9, H=9, P=10, U=10, V=5, Q=5, O=4, E=2, T=5, I=9, J=9)
    assert K.ARMS["A"]["A2"] == K.ARMS["A"]["A7"]
    assert K.ARMS["M"]["M1"] == K.ARMS["A"]["A6"] and K.ARMS["M"]["M2"] == K.ARMS["C"]["C1"] and K.ARMS["D"]["select"] == K.ARMS["L"]["select"]
    assert [len(K.ARMS["M"][f"M{k}"].policies) for k in range(1, 9)] == [1, 1, 2, 1, 6, 2, 6, 6] and replace(K.ARMS["R"]["S2"], draw_seed=0) == K.ARMS["M"]["M5"]
    for name, arms in S.ARMS.items():
        assert set(arms) | {K.TARGET, K.RECYCLING, *K.PUBLIC.get(name, ()), *((S.DFLASH,) if name == "H" else ())} >= {a for pair in S.PAIRS[name] for a in pair} and (name in "LDGHTIJ" or K.TARGET not in S.NAMES[name]) and set(arms) <= set(S.NAMES[name])
        for a, c in arms.items():
            assert not c.costs or c.costs in K.CONSTANTS or c.costs == "nomem_s13", a
            assert bool(c.costs) == (c.stop != "cost") and c.width == 64
        for group in S.SAME[name]:          # one guide, one set of constants: the same drafts
            assert len({(arms[a].guide or "tuned:hsrd", arms[a].costs, arms[a].text_rate, arms[a].target_nodes) for a in group}) == 1
    assert K.ARMS["A"]["A5"].policies == ("none", "fixed:n", "bucket:n", "tuned:n", "mimir:n", "mimirx:n") and K.ARMS["A"]["A5"].call_ms == (31.2, 37.4)
    assert K.ARMS["C"]["C7"].policies[:2] == ("fixed:hsrd1", "bucket:hsrd1") and K.ARMS["C"]["C2"].guide == "tuned:hsrdn"
    assert K.needed("A") == ["full", "useless", "bare", "bare_noisy"] and L.widest((31.2, 37.4)) == pytest.approx(567.2)


def test_workloads():
    for name, shape in dict(A=(300, 80, 6032, 6032, 0), L=(200, 20, 2996, 3016, 0), C=(300, 80, 6032, 6032, 3), M=(300, 80, 6032, 6032, 4), D=(300, 80, 6032, 6032, 0), R=(100, 80, 6032, 6032, 0), N=(300, 80, 6032, 6032, 0), P=(300, 80, 6032, 6032, 0), U=(300, 80, 6032, 6032, 4), G=(300, 80, 6032, 6032, 0), H=(200, 20, 2996, 3016, 0), V=(300, 80, 6032, 6032, 0), Q=(300, 80, 6032, 6032, 0),
                            O=(100, 80, 6032, 6032, 0), E=(300, 80, 6032, 6032, 0), I=(300, 80, 6032, 6032, 0), J=(200, 20, 2996, 3016, 0)).items():
        prompts, outside, store, documents, more, eos, models = K.workload(name)
        assert (len(prompts), len(outside), len(store), len(documents), len(more)) == shape and len(models) == 2 and eos
        assert not {i for i, _, _ in prompts} & {i for i, _, _ in outside}
        assert all(len(x) == (3000 if name == "C" else (160, 80, 80, 160)[k]) and min(map(len, x)) > 8 and max(map(max, x)) < 151936 for k, x in enumerate(more))
    assert [sum(map(len, x)) for x in K.workload("M")[4]] == [33538, 15367, 60741, 30230]      # the counts of the README beside the files
    first = K.workload("R")[0]
    assert K.shuffled(first, 0) == first != K.shuffled(first, 1) != K.shuffled(first, 2) and all(sorted(K.shuffled(first, k)) == sorted(first) for k in (1, 2))
    gold = K.known_targets()
    assert set(gold) == {i for i, _, _ in K.workload("B")[0]} and all(0 < len(t) <= 256 for t in gold.values())


@pytest.mark.parametrize("old,name", [("tuned64_fc", "tuned:hsrd"), ("tuned64_fc_noise4", "tuned:hsrdn"), ("nomem", "none")])
def test_a_policy_alone_is_the_engine_of_session_12(setting, monkeypatch, old, name):  # noqa: F811
    monkeypatch.setattr(F, "HAZARD_PRIOR", EASY)
    new, state, runs = decode(K.lineup(name, costs="full"), setting)
    e, was = L.make(M.SCENARIO9[old], EOS, 48, setting[4]), L.rule(M.SCENARIO9[old], 30., .02)
    q, p, prompts, _, _ = setting
    with torch.inference_mode():
        ref = [M.run(q, p, t, e, EOS, LIMIT, was) for _, _, t in prompts]
    assert drafts(runs) == drafts(ref) and [[r["q_packets"] for r in x["rounds"]] for x in runs] == [[r["q_packets"] for r in x["rounds"]] for x in ref]
    assert state.w == pytest.approx(was.w, abs=1e-5) and new.K == 1


def test_sources_are_kept_apart(setting):  # noqa: F811
    """a policy without a source needs the same calls whether or not the memory holds that source"""
    _, _, prompts, gold, documents = setting
    more = extras(documents)

    def calls(policies, documents, more, noise=0):
        s = K.make(replace(K.lineup(*policies, guide=policies[0], costs="full"), noise=noise), EOS, 48, documents, more)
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
        return np.array(out)
    names = ("tuned:hsrd", "tuned:hrd", "tuned:hsrd1", "tuned:n", "mimirx:hsrd", "mimirx:hsrd1", "mimirx:hrd")
    both = calls(names, documents, more, 4)
    for i, name in enumerate(names):
        sources = name.split(":")[1]
        alone = calls((name,), documents if set("sn") & set(sources) else [], more, 4 if "n" in sources else 0)
        assert (alone[:, 0] == both[:, i]).all(), name
    totals = dict(zip(names, both.sum(0)))
    assert totals["tuned:hsrd"] < totals["tuned:hrd"] <= totals["tuned:n"]


@pytest.mark.parametrize("name", ["A", "C", "L", "M", "R", "N"])
def test_arms_with_one_guide_draft_the_same(setting, monkeypatch, name):  # noqa: F811
    monkeypatch.setattr(F, "HAZARD_PRIOR", EASY)
    more = (*extras(setting[4]), *extras(setting[4])[:name == "M"]) if name in "CM" else ()
    groups = K.SAME[name] or (("tuned_noisy",), ("select_bare",))
    for group in groups:
        runs = {a: decode(K.ARMS[name][a], setting, more=more) for a in group}
        for a in group:
            e, _, out = runs[a]
            assert drafts(out) == drafts(runs[group[0]][2]), a
            new = K.make(K.ARMS[name][a], EOS, 48, setting[4], more)
            for (_, _, prompt), x in zip(setting[2], out):
                new.replay(prompt, x, F.DRAFT, LIMIT)
            assert new.weights() == e.weights() and new.totals == pytest.approx(e.totals) and new.round == e.round


def test_the_draw_on_time(setting, monkeypatch):  # noqa: F811
    monkeypatch.setattr(F, "HAZARD_PRIOR", EASY)
    cfg = K.ARMS["A"]["A3"]
    e, _, runs = decode(cfg, setting)
    rows = [dict(runs=dict(A3=x)) for x in runs]
    for r in (r for x in runs for r in x["rounds"]):
        assert r["V"][0] == r["E"][0] == len(r["draft"]) and all(0 <= b <= a for a, b in zip(r["V"], r["E"]))       # no tree: every call is empty
    s = S.draw(rows, "A3", cfg)
    assert s["probabilities_differ"] == 0 and s["within_bound"] and s["policies"][0] == "none"
    assert e.totals[0] == pytest.approx(31.2 * s["calls"]["none"])
    rng = np.random.default_rng(0)
    for _ in range(200):                # the bound, for losses in ms
        totals, spread, mean, reach = [0.] * 6, 0., 0., L.widest(K.CALL_MS)
        for _ in range(int(rng.integers(1, 200))):
            V = rng.integers(1, 17, size=6)
            loss = L.losses(V, [rng.integers(0, v + 1) for v in V], K.CALL_MS)
            assert max(loss) - min(loss) <= reach + 1e-9
            mean += float(np.dot(L.probabilities(totals, spread, reach), loss))
            totals, spread = [a + b for a, b in zip(totals, loss)], spread + (max(loss) - min(loss)) ** 2
        assert mean - min(totals) <= L.bound(6, spread, reach) + 1e-6


def test_text_rate_and_target_nodes_do_not_depend_on_the_drawn_policy(setting, monkeypatch):  # noqa: F811
    monkeypatch.setattr(F, "HAZARD_PRIOR", EASY)
    seen = {}
    original = M.target_nodes

    def spy(function, handle, draft, roots, budget, room):
        paths = original(function, handle, draft, roots, budget, room)
        assert len(paths) <= budget and all(p[:i] in paths or tuple(draft[:i]) == p[:i] for p in paths for i in range(1, len(p)))       # closed: every parent is there
        assert all(len(p) <= room and not set(p[:-1]) & EOS and tuple(draft[:len(p)]) != p for p in paths)
        seen.setdefault(current, []).append((tuple(draft), frozenset(paths)))
        return paths
    monkeypatch.setattr(M, "target_nodes", spy)
    monkeypatch.setattr(L, "target_nodes", spy)
    for a, b in (("B6", "B10"), ("B7", "B11")):
        out = {}
        for current in (a, b):
            _, state, runs = decode(K.ARMS["B"][current], setting)
            out[current] = drafts(runs), state.rate, runs
        assert out[a][0] == out[b][0] and out[a][1] == pytest.approx(out[b][1], abs=1e-12) and out[a][1] != F.Handoff().rate
    assert seen["B7"] == seen["B11"] and max(len(p) for _, p in seen["B7"]) > 8
    current = "B2"
    decode(K.ARMS["B"]["B2"], setting)


def program(setting, tmp_path, monkeypatch, name):  # noqa: F811
    """the whole driver on a tiny model and six prompts; returns go(folder, *arguments, pack=)"""
    import device_profile
    import huggingface_hub
    import mimir_session5
    import suffix_lab.runtime as R
    q, p, prompts, gold, documents = setting
    documents = documents[:26]
    outside = [(f"out{i}", "x", t[1:] + t[:1]) for i, (_, _, t) in enumerate(prompts)]
    names = ("meta-llama/Llama-3.2-1B-Instruct", "meta-llama/Llama-3.1-8B-Instruct") if name in "LJ" else ("Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-7B-Instruct")
    monkeypatch.setattr(F, "HAZARD_PRIOR", EASY)
    monkeypatch.setattr(K, "workload", lambda x: (prompts, outside, documents[2:], documents, (*extras(documents), documents[:3]) if x in "CMU" else (), EOS, dict.fromkeys(names, "a")))
    monkeypatch.setattr(K, "known_targets", lambda: gold)
    monkeypatch.setattr(K, "SKIP", 1)
    monkeypatch.setattr(K, "CALIBRATION", 3)
    monkeypatch.setattr(K, "CHOICE_PROMPTS", 3)
    monkeypatch.setattr(K, "LIMIT", LIMIT)
    monkeypatch.setattr(K, "LIMITS", dict(D=LIMIT))
    monkeypatch.setattr(S, "REPEATED", 6)
    monkeypatch.setattr(K, "PROBES", 8)
    monkeypatch.setattr(K, "SEEDED", 3)
    monkeypatch.setattr(K, "TIMED", 2)
    q.save_pretrained(tmp_path/"q"), p.save_pretrained(tmp_path/"p")
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda *a, **k: type("Words", (), dict(decode=lambda self, t, **k: " ".join(map(str, t))))())
    monkeypatch.setattr(K.subprocess, "run", lambda *a, _run=subprocess.run, **k: type("Done", (), dict(stdout='{"held_mib": 1}')) if "--memory" in a[0] else _run(*a, **k))
    monkeypatch.setattr(mimir_session5, "seeds", lambda _: 4)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *a, **k: str(tmp_path/"p"))
    monkeypatch.setattr(device_profile, "check", lambda torch: ["T4", "T4"])
    monkeypatch.setattr(R, "load_model", lambda *a, **k: q)
    monkeypatch.setattr(R, "load_target", lambda *a, **k: (p, "fp16", None))

    def go(folder, *more, pack=name):
        monkeypatch.setattr(sys, "argv", ["x", "--output", str(tmp_path/folder), "--revision", "r", "--pack", pack, *more])
        K.main()
    return go


@pytest.mark.parametrize("name", ["A", "L", "B", "C", "M", "D", "R", "N", "P", "U", "V", "T", "I", "J"])
def test_the_program_from_start_to_resume(setting, tmp_path, monkeypatch, name):  # noqa: F811
    import kaggle_mimir
    go, (_, _, _, gold, _) = program(setting, tmp_path, monkeypatch, name), setting
    file, session = K.archive(name), K.SESSION[name]
    folder = "R2" if name == "R" else name
    with torch.inference_mode():
        if name == "R":
            go("one", pack="M")
        go("one")
        for f in ("005",) if name in "LTIJ" else ("004", "005"):       # Token Recycling's saved state may be one prompt ahead, not two
            (tmp_path/f"one/{folder}/{f}.json").unlink()
        X.pack(tmp_path/"one", file)
        assert kaggle_mimir.find_resume(tmp_path/"one", session) == tmp_path/"one"/file
        go("two", "--resume", str(tmp_path/"one"/file))
    manifest = json.loads((tmp_path/"two/manifest.json").read_text())["packs"][name]
    wanted = set(K.needed(name)) | ({"nomem_s13"} if name == "A" else set())
    assert set(manifest["costs"]) == wanted and all(c["rate"] > 0 for c in manifest["costs"].values()) and (name != "B" or manifest["target_nodes"] in K.NODES)
    assert json.loads((tmp_path/f"two/costs_{name}.json").read_text()) == json.loads((tmp_path/f"one/costs_{name}.json").read_text())
    rows = [json.loads(f.read_bytes()) for f in sorted((tmp_path/"two"/folder).glob("*.json"))]
    arms = {*K.ARMS[name], *K.PUBLIC.get(name, ()), *(() if name in K.RECORDED else (K.TARGET,)), *((K.RECYCLING,) if name == "T" else ())}
    assert len(rows) == 6 and all(set(r["runs"]) == arms and not r["drafts"] and not r["outputs"] for r in rows)
    monkeypatch.setattr(S, "known_targets", lambda: gold)
    monkeypatch.setattr(sys, "argv", ["x", str(tmp_path/"two"/file), "--out", str(tmp_path/"scored")])
    S.main()
    everything = json.loads((tmp_path/"scored/scores.json").read_text())
    if name == "R":
        x = json.loads((tmp_path/"two/probes_R.json").read_text())
        assert len(x["rounds"]) == 8 and everything["replay"]["drawn_policy_equal"] and all(all(r["same_draft"]) and r["calls"] == r["V"] for r in x["rounds"])
        assert set(everything) == {"M", *K.ORDERS, "replay", "repeats"} and len(everything["repeats"]["tokens_per_second"]) == 9
        assert json.loads((tmp_path/"two/costs_R.json").read_text())["bare"] == json.loads((tmp_path/"two/costs_M.json").read_text())["bare"]
        return
    if name == "D":
        assert set(json.loads((tmp_path/"two/texts_D.json").read_text())) == set(gold) and json.loads((tmp_path/"two/divergence_D.json").read_text()) == []
    if name in "PUV":
        found = json.loads((tmp_path/f"two/prices_{name}.json").read_text())
        assert found == json.loads((tmp_path/f"one/prices_{name}.json").read_text()) and manifest["prices"] == {k: v for k, v in found.items() if k != "log"} and set(found["fitted"]) == set(found["measured"]) and len(found["log"]) == (12 if name == "V" else 11)
        drawn = everything[name]["result"]["draws"]
        assert {a for a, v in drawn.items() if "time" in v} == {a for a, c in K.ARMS[name].items() if c.prices} == dict(P={"P4", "P5", "P8", "P9"}, U={"U5"}, V={"P4"})[name]
        assert all(v["time"]["c_bar"] == round(16 * max(found["fitted"].values()) - min(found["fitted"].values()), 1) for v in drawn.values() if "time" in v)
        assert all(v["differ_from_log"] == 0 for v in everything[name]["result"]["guides"].values()) and set(json.loads((tmp_path/f"two/texts_{name}.json").read_text())) == set(gold)
        if name == "P":
            assert everything["replay_threads"]["policies"] == 32 and set(everything["replay_threads"]["ms"]) == {"1", "2"} and everything["replay_threads"]["rounds"] == sum(len(r["runs"]["P4"]["rounds"]) for r in rows[:2])
            assert len(S.conditions("P", everything["P"]["result"])) == 3
        assert "Rút theo thời gian" in (tmp_path/"scored/report.md").read_text()
    if name == "N":
        assert set(json.loads((tmp_path/"two/texts_N.json").read_text())) == set(gold)
        x = everything["seeds"]
        assert x["verdicts"] == {"P262": True} and all(a == b > 0 for a, b in x["rounds_equal"].values()) and x["same_guides"] == [True, True] and x["first_difference"] == [None, None]
        logged = [json.loads(t) for t in (tmp_path/"scored/per_round.jsonl").read_text().splitlines()]
        assert all({"guide", "ybar", "rate"} <= set(t) and ("from_nodes" in t) == (t["arm"] not in ("N2", "N3", "N4")) for t in logged if t["arm"] != "N1") and {t["arm"] for t in logged} == set(K.ARMS["N"]) - {"N1"}
        assert all(v["differ_from_log"] == 0 for v in everything["N"]["result"]["guides"].values()) and set(everything["N"]["result"]["nodes"]) == {"N5", "N6", "N7", "N8", "N9", "N10"}
        assert everything["N"]["answers"] == {} and everything["N"]["conditions"] == {} and len(S.conditions("N", everything["N"]["result"])) == 4
    s = everything[name]
    assert s["next"].startswith("Gói chưa đủ") and s["verdicts"] == {}
    assert all(v["within_bound"] and not v["probabilities_differ"] for v in s["result"]["draws"].values()) and all(v["share"] == 1 for v in s["result"]["same_drafts"].values())
    assert set(s["result"]["draws"]) == {a for a, c in K.ARMS[name].items() if len(c.policies) > 1}
    assert len((tmp_path/"scored/per_round.jsonl").read_text().splitlines()) == sum(v["rounds"] for v in s["result"]["draws"].values()) + sum(len(r["runs"][a]["rounds"]) for r in rows for a, c in K.ARMS[name].items() if c.means and len(c.policies) == 1)
    assert len((tmp_path/"scored/per_prompt.csv").read_text().splitlines()) == 1 + 6 * len(arms)
    verdict = S.verdicts(name, s["result"])       # evaluates every prediction once
    assert len(verdict) == dict(A=12, L=6, B=9, C=6, M=11, D=2, N=13, P=12, U=11, V=6, T=8, I=9, J=8)[name]


def test_the_session_is_launched_with_both_packages():
    import kaggle_mimir
    for n, packs in ((14, ("A", "L")), (15, ("B", "C")), (16, ("M", "D", "R")), (17, ("N",)), (18, ("P", "U")), (19, ("V", "Q", "O", "E")), (20, ("T",)), (21, ("I", "J"))):
        archive, _, driver, processes, scorer, folders = kaggle_mimir.SESSIONS[n]
        assert folders == {16: ("M", "D", *K.ORDERS), 19: ("V", "Q", *K.AGAIN)}.get(n, packs) and [x[1] for x in processes] == list(packs) and all(K.SESSION[x] == n and K.archive(x) == archive for x in packs)
        assert (ROOT/"scripts"/driver).is_file() and (ROOT/"scripts"/scorer).is_file()
    assert kaggle_mimir.ACCESS[14] == kaggle_mimir.ACCESS[21] == ["--pack", "access"] and not {15, 16, 17, 18, 19, 20} & set(kaggle_mimir.ACCESS)


SPEED = dict(
    A={"A1": 1., "A2": 1.98, "A3": 1.74, "A4": 1.04, "A5": 1.08, "A6": 1.75, "A7": 1.98, "A8": 1.94, "A9": 1.68, "A10": 1.77},
    L={K.TARGET: 1., K.SUFFIX: 1.5, K.RECYCLING: 1.7, "nomem": 1.85, "tuned_cost": 3.05, "select": 2.97, "select_bare": 2.72, "tuned_noisy": 2.7, "select_noisy": 2.95},
    B={"B1": 1., "B2": 1.02, "B3": .98, "B4": .985, "B5": .97, "B6": .97, "B7": .99, "B8": .98, "B9": .978, "B10": .967, "B11": .987},
    C={"C0": 1., "C1": .9, "C2": .985, "C3": .985, "C4": .987, "C5": .983, "C6": .996, "C7": .996, "C8": .996},
    M={"M1": 1., "M2": 1.01, "M3": 1.01, "M4": 1.115, "M5": 1.11, "M6": 1.095, "M7": 1.12, "M8": .995},
    D={K.TARGET: 1., "select": 3.3},
    N={"N1": 1., "N2": 1.11, "N3": 1.07, "N4": 1.105, "N5": 1.22, "N6": 1.14, "N7": 1.21, "N8": 1.23, "N9": 1.23, "N10": 1.07},
    P={"P1": 1., "P2": 1.11, "P3": 1.07, "P4": 1.1, "P5": 1.13, "P6": 1.065, "P7": 1.215, "P8": 1.17, "P9": 1.235, "P10": 1.135},
    U={"U0": 1., "U1": 1.07, "U2": 1.12, "U3": 1.084, "U4": 1.115, "U5": 1.103, "U6": 1.135, "U7": 1.095, "U8": .98, "U9": .995})
SPEED |= dict(
    V={"P1": 1., "P3": 1.074, "P4": 1.094, "P10": 1.075, "P11": 1.075}, Q={"Q1": 1., "Q2": .972, "Q3": .996, "Q4": .995, "Q5": .975},
    T={K.TARGET: 1., K.RECYCLING: 1.55, "T1": 2.02, "T2": 2.06, "T3": 2.08, "T4": 2.06, "T5": 2.07},
    I={K.TARGET: 1., K.SUFFIX: 1.94, K.RECYCLING: 1.8, "select": 3.47, "select_noisy": 3.42, "moving": 3.48, "moving_noisy": 3.43, "tuned": 3.52, "tuned_noisy": 3.2, "tuned_cost": 3.56, "learned_cost": 3.57, "learned": 3.52},
    J={K.TARGET: 1., K.SUFFIX: 1.7, K.RECYCLING: 1.98, "select": 3.78, "select_noisy": 3.77, "moving": 3.79, "moving_noisy": 3.78, "tuned": 3.86, "tuned_noisy": 3.54, "tuned_cost": 3.9, "learned_cost": 3.88, "learned": 3.84})
SPEED |= dict.fromkeys(K.AGAIN, {a: SPEED["V"][a] for a in ("P1", "P3", "P10", "P11")})
PRICES = dict(fitted={"none": 36., "full": 36.3} | {f"{a}{n}": 36. + .4 * ((a == "s") + n) for a in "s-" for n in range(5) if a == "s" or n}, again=36.1)
PRICES["measured"] = PRICES["fitted"]
SPEED["G"] = {K.TARGET: 1., K.SUFFIX: 2.5, K.RECYCLING: 2.4, "nomem": 3.2, "tuned_cost": 5.17, "select": 5.02, "select_bare": 4.6, "tuned_noisy": 4.6, "select_noisy": 5.02, "tuned_cost32": 5.7, "moving32": 5.55, "moving32_bare": 5.05}
SPEED["H"] = {K.TARGET: 1., K.SUFFIX: 1.9, K.RECYCLING: 2.4, S.DFLASH: 3.17, "nomem": 3., "tuned_cost": 4.51, "select": 4.38, "select_bare": 4.05, "tuned_noisy": 4.1, "select_noisy": 4.38, "tuned_cost32": 4.95, "moving32": 4.82, "moving32_bare": 4.4}


def asked(name):
    """prompts of a package; Spec-Bench: ids and tasks without tokens, which need the tokenizer"""
    if name == "T":
        from mimir_session3 import spec_questions
        group = {number: g for part in (1, 2) for number, g, _ in spec_questions(part)}
        return [(i, group[int(i.split(":")[0])], []) for ids, _ in K.spec_manifests().values() for i in ids]
    return K.shuffled(K.workload("O")[0], K.AGAIN.index(name) + 1) if name in K.AGAIN else K.workload(name)[0]


def fake(name, change=(), n=None, broken=""):
    prompts, rows, speed, state = asked(name), [], SPEED[name] | dict(change), {}
    for i, (pid, d, _) in enumerate(prompts[:n]):
        runs = {}
        for a, v in speed.items():
            cfg, rounds = S.ARMS.get(name, K.ARMS.get(name))[a] if a in S.ARMS.get(name, K.ARMS.get(name)) else None, []
            many = cfg is not None and len(cfg.policies) > 1
            for t in range(20 if cfg else 0):
                x = dict(offset=5 * t, draft=[1] * (5 if a != broken else 4), main_accepted=4, emitted=[1] * 5, q_packets=3)
                if many:
                    names = cfg.policies
                    totals, spread = state.setdefault(a, ([0.] * len(names), 0.))
                    V = [5 if k == "none" else 2 if cfg.means and k in ("mimirx:hsrdn", "tuned:hsrd") or cfg.prices and k == "mimirx:hsrd" else 3 for k in names]
                    V = [(5 if k == "tuned:hsrd" else 6) if name == "Q" else v for k, v in zip(names, V)]
                    c = S.priced(cfg, PRICES)
                    E = [5 if k == "none" else 1 for k in names]
                    x |= dict(policy=1, p=L.certain(len(names), 1) if cfg.always else [round(y, 6) for y in L.probabilities(totals, spread, L.widest(cfg.call_ms, c))], V=V, replay_ms=1., wait_ms=0.) | (dict(E=E) if cfg.call_ms else {})
                    loss = L.losses(V, E, cfg.call_ms, c)
                    state[a] = [b + y for b, y in zip(totals, loss)], spread + (max(loss) - min(loss)) ** 2
                    if cfg.means:
                        x |= dict(guide=L.leader(totals) if cfg.moving else names.index(cfg.guide), ybar=[2.] * len(names), rate=.05)
                if cfg and cfg.target_nodes:
                    x |= dict(nodes=30, accepted=5)
                rounds.append(x)
            runs[a] = dict(tokens=[1] * 100, rounds=rounds, counts=dict(wall_ms=3000. / v * (1 + i % 7 / 50), draft_forwards=60 if cfg else 0, rounds=20, draft_ms=900., verify_ms=900., target_build_ms=2.))
        rows.append(dict(id=pid, dataset=d, outputs={}, drafts={}, runs=runs))
    return rows


@pytest.mark.parametrize("name,change,broken", [("A", {"A5": .95}, {"P199"}), ("A", {"A2": 1.7}, {"P200", "P207"}), ("L", {K.RECYCLING: 2.9}, {"P210", "P212"}),
                                                ("B", {"B7": 1.05}, {"P219", "P221"}), ("C", {"C6": .97}, {"P227"}),
                                                ("M", {"M5": 1.0}, {"P234", "P235", "P236"}), ("D", {"select": 2.8}, {"P244"}),
                                                ("N", {"N7": 1.17}, {"P255"}), ("N", {"N9": 1.27}, {"P256"}), ("N", {"N4": 1.06}, {"P251", "P252"}), ("P", {"P5": 1.105}, {"P281", "P282"}), ("P", {"P9": 1.2}, {"P285"}), ("U", {"U5": 1.07}, {"P295"}), ("G", {"tuned_cost32": 5.2}, {"P266"}), ("H", {"select_bare": 3.1}, {"P270"}),
                                                ("V", {"P4": 1.07}, {"P304"}), ("V", {"P10": 1.05}, {"P302", "P303", "P304"}), ("Q", {"Q2": 1.01}, {"P308", "P310"}), ("Q", {"Q4": .97}, {"P309"}), ("Q", {"Q5": 1.}, {"P311"}), ("T", {K.RECYCLING: 2.1}, {"P320", "P324"}), ("T", {"T5": 1.9}, {"P323"}),
                                                ("T", {"T4": 1.95}, {"P322"}), ("I", {"select_noisy": 3.2}, {"P331", "P332"}), ("I", {"moving": 3.3}, {"P330"}), ("J", {K.RECYCLING: 2.3}, {"P337"}), ("J", {"moving_noisy": 3.5}, {"P340"})])
def test_verdicts(name, change, broken):
    gold = {i: [1] * 100 for i, _, _ in asked(name)}
    s = S.score(name, fake(name), gold, prices=PRICES)
    assert all(s["verdicts"].values()), s["verdicts"]
    text = S.markdown(name, s, dict(costs={k: dict(q_ms=30., rate=.05, p_ms=80.) for k in K.needed(name)}, target_nodes=16) | (dict(prices=PRICES) if name in "PUVQ" else {}))
    assert S.TITLES[name] in text and "None" not in text
    assert {k for k, v in S.score(name, fake(name, change), gold, prices=PRICES)["verdicts"].items() if not v} == broken
    assert S.score(name, fake(name, n=40), gold, prices=PRICES)["verdicts"] == {}
    if name in "NGHPVQ":
        assert all(s["conditions"].values()) and "Điều kiện của kịch bản" in text and "độ lệch chuẩn bootstrap" in text
        assert (name != "N" or not any(S.score(name, fake(name, dict(N7=1.13)), gold)["conditions"][k] for k in ("N7 không chậm hơn N5 quá 1%",)))
        assert name != "N" or S.score("N", fake("N"), gold, gb10=True)["verdicts"] == dict.fromkeys(("P275", "P276", "P277", "P278"), True)


# ---- package D
def test_the_grader():
    import mimir_quality as Q
    gold = Q.gold()
    assert set(gold) == {i for i, _, _ in K.workload("D")[0]}
    wrong = {"humaneval": 0, "mbpp": 0}
    for i, g in gold.items():           # every reference answer is right, and a wrong one is not
        d = i.split(":")[0]
        if d in ("gsm8k", "math500"):
            assert Q.grade(d, f"So \\(\\boxed{{{g['answer']}}}\\).", g)[1] and not Q.grade(d, f"\\boxed{{{g['answer']}+1}}", g)[1], i
        else:
            code = (g["prompt"] if d == "humaneval" else "") + g["reference"].replace("\r", "")
            assert Q.grade(d, f"Here it is.\n```python\n{code}\nassert False\n```", g)[1], i
            wrong[d] += Q.grade(d, "```python\n" + code[:len(code) // 2] + "\n```", g)[1]
    assert wrong["humaneval"] <= 2 and wrong["mbpp"] <= 5            # half a program
    question = dict(question="Ann has 96 potatoes. 6 potatoes give 36 hash browns.", answer="576")
    assert Q.grade("gsm8k", "It is 96 / 6 = 16.\n\nSo she makes 576 hash browns from 96 potatoes.", question)[1]
    same = (("\\frac{1}{2}", "0.5"), ("\\dfrac12", "\\frac{1}{2}"), ("4 \\text{ inches/second}", "4"), ("(3, \\frac{\\pi}{2})", "\\left( 3, \\frac{\\pi}{2} \\right)"), ("x = 5", "5"), ("11{,}111", "11111"),
            ("2\\sqrt{3}", "\\sqrt{12}"), ("90^\\circ", "90"), ("\\$1,250", "1250"))
    other = (("3x", "3"), ("[1,2)", "(1,2)"), ("1,2", "12"), ("\\frac{1}{3}", "0.33"), ("-5", "5"), (None, "1"), ("(1,2),(3,4)", "(1,2)"))
    assert all(Q.same_answer(*x) for x in same)
    assert not any(Q.same_answer(*x) for x in other)


def test_programs_cannot_pass_by_accident():
    import mimir_quality as Q
    assert Q.passes("print('all tests passed')") and not Q.passes("raise SystemExit(0)") and not Q.passes("import time\ntime.sleep(60)") and not Q.passes("x = [0] * 10**10\nprint('all tests passed')")


def test_fp32_layer_by_layer_is_the_model(setting, tmp_path):  # noqa: F811
    import mimir_quality as Q
    _, p, prompts, gold, _ = setting
    p.save_pretrained(tmp_path)
    prefixes = [list(t) + gold[i][:k] for k, (i, _, t) in enumerate(prompts)]
    with torch.inference_mode():
        layered = Q.fp32_logits(p, tmp_path, prefixes)
        for x, got in zip(prefixes, layered, strict=True):
            assert torch.allclose(p.float()(torch.tensor([x])).logits[0, -1], got, atol=1e-4)
        row = Q.divergences(p, tmp_path, [dict(id="a", arm="select", position=0, prefix=prefixes[0], reference_token=gold[prompts[0][0]][0], other_token=5)])[0]
    assert row["fp32_choice"] == row["fp16_choice"] == row["reference_token"] and row["reference_fp32"] >= row["other_fp32"] and "prefix" not in row


def test_quality_files(tmp_path, monkeypatch):
    prompts = K.workload("D")[0]
    rows = fake("D")
    from mimir_quality import gold as answers
    truth, texts = answers(), {}
    for r in rows:
        for a, x in r["runs"].items():
            x["tokens"] = [1] * (1024 if r["id"] == prompts[0][0] else 100)
        texts[r["id"]] = {a: f"\\boxed{{{truth[r['id']]['answer']}}}" if r["dataset"] in ("gsm8k", "math500") and not (a == "select" and r["id"] == "math500:26") else "" for a in r["runs"]}
    (tmp_path/"texts_D.json").write_text(json.dumps(texts))
    place = dict(id="math500:26", arm="select", position=3, reference_token=7, other_token=8, reference_fp16=1., other_fp16=1., reference_fp32=1., other_fp32=1.1, fp16_choice=7, fp32_choice=8)
    (tmp_path/"divergence_D.json").write_text(json.dumps([place]))
    x = S.quality(rows, tmp_path, None, tmp_path)
    assert x["quality"]["all"]["correct"] == {K.TARGET: 150, "select": 149} and x["quality"]["math500"]["only_target"] == ["math500:26"] and x["quality"]["all"]["truncated"] == {K.TARGET: 1, "select": 1}
    assert x["divergence"]["fp32_sides_with"] == dict(target=0, MimirDraft=1, neither=0) and len((tmp_path/"divergence.csv").read_text().splitlines()) == 2 and (tmp_path/"quality.csv").is_file()
