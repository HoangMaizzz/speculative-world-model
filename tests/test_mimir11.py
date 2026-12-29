"""Sessions 14 and 15: policies by source, the draw on time, nodes for the target, the text rate, each package from start to resume, scoring."""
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


def decode(cfg, setting, costs=GUESS, more=()):  # noqa: F811
    q, p, prompts, gold, documents = setting
    e, state, out = K.make(cfg, EOS, 48, documents, more), K.stop_rule(cfg, costs), []
    with torch.inference_mode():
        for pid, _, prompt in prompts:
            out.append(M.run(q, p, prompt, e, EOS, LIMIT, state))
            assert out[-1]["tokens"] == gold[pid]
    return e, state, out


def drafts(runs):
    return [[(r["draft"], r["emitted"]) for r in x["rounds"]] for x in runs]


def test_the_arms_are_those_of_the_script():
    assert {n: len(a) for n, a in K.ARMS.items()} == dict(A=10, L=6, B=11, C=9)
    assert K.ARMS["A"]["A2"] == K.ARMS["A"]["A7"]
    for name, arms in K.ARMS.items():
        assert set(arms) | {K.TARGET, *K.PUBLIC.get(name, ())} >= {a for pair in S.PAIRS[name] for a in pair} and (name == "L" or K.TARGET not in S.NAMES[name]) and set(arms) <= set(S.NAMES[name])
        for a, c in arms.items():
            assert not c.costs or c.costs in K.CONSTANTS or c.costs == "nomem_s13", a
            assert bool(c.costs) == (c.stop != "cost") and c.width == 64
        for group in K.SAME[name]:          # one guide, one set of constants: the same drafts
            assert len({(arms[a].guide or "tuned:hsrd", arms[a].costs, arms[a].text_rate, arms[a].target_nodes) for a in group}) == 1
    assert K.ARMS["A"]["A5"].policies == ("none", "fixed:n", "bucket:n", "tuned:n", "mimir:n", "mimirx:n") and K.ARMS["A"]["A5"].call_ms == (31.2, 37.4)
    assert K.ARMS["C"]["C7"].policies[:2] == ("fixed:hsrd1", "bucket:hsrd1") and K.ARMS["C"]["C2"].guide == "tuned:hsrdn"
    assert K.needed("A") == ["full", "useless", "bare", "bare_noisy"] and L.widest((31.2, 37.4)) == pytest.approx(567.2)


def test_workloads():
    for name, shape in dict(A=(300, 80, 6032, 6032, 0), L=(200, 20, 2996, 3016, 0), C=(300, 80, 6032, 6032, 3)).items():
        prompts, outside, store, documents, more, eos, models = K.workload(name)
        assert (len(prompts), len(outside), len(store), len(documents), len(more)) == shape and len(models) == 2 and eos
        assert not {i for i, _, _ in prompts} & {i for i, _, _ in outside}
        assert all(len(x) == 3000 and min(map(len, x)) > 8 and max(map(max, x)) < 151936 for x in more)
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


@pytest.mark.parametrize("name", ["A", "C", "L"])
def test_arms_with_one_guide_draft_the_same(setting, monkeypatch, name):  # noqa: F811
    monkeypatch.setattr(F, "HAZARD_PRIOR", EASY)
    more = extras(setting[4]) if name == "C" else ()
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


@pytest.mark.parametrize("name", ["A", "L", "B", "C"])
def test_the_program_from_start_to_resume(setting, tmp_path, monkeypatch, name):  # noqa: F811
    import device_profile
    import huggingface_hub
    import kaggle_mimir
    import mimir_session5
    import suffix_lab.runtime as R
    q, p, prompts, gold, documents = setting
    documents = documents[:26]
    outside = [(f"out{i}", "x", t[1:] + t[:1]) for i, (_, _, t) in enumerate(prompts)]
    names = ("meta-llama/Llama-3.2-1B-Instruct", "meta-llama/Llama-3.1-8B-Instruct") if name == "L" else ("Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-7B-Instruct")
    monkeypatch.setattr(F, "HAZARD_PRIOR", EASY)
    monkeypatch.setattr(K, "workload", lambda _: (prompts, outside, documents[2:], documents, extras(documents) if name == "C" else (), EOS, dict.fromkeys(names, "a")))
    monkeypatch.setattr(K, "known_targets", lambda: gold)
    monkeypatch.setattr(K, "SKIP", 1)
    monkeypatch.setattr(K, "CALIBRATION", 3)
    monkeypatch.setattr(K, "CHOICE_PROMPTS", 3)
    monkeypatch.setattr(K, "LIMIT", LIMIT)
    monkeypatch.setattr(K.subprocess, "run", lambda *a, _run=subprocess.run, **k: type("Done", (), dict(stdout='{"held_mib": 1}')) if "--memory" in a[0] else _run(*a, **k))
    monkeypatch.setattr(mimir_session5, "seeds", lambda _: 4)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *a, **k: "nowhere")
    monkeypatch.setattr(device_profile, "check", lambda torch: ["T4", "T4"])
    monkeypatch.setattr(R, "load_model", lambda *a, **k: q)
    monkeypatch.setattr(R, "load_target", lambda *a, **k: (p, "fp16", None))

    def go(folder, *more):
        monkeypatch.setattr(sys, "argv", ["x", "--output", str(tmp_path/folder), "--revision", "r", "--pack", name, *more])
        K.main()
    file, session = K.archive(name), K.SESSION[name]
    with torch.inference_mode():
        go("one")
        for f in ("005",) if name == "L" else ("004", "005"):       # Token Recycling's saved state may be one prompt ahead, not two
            (tmp_path/f"one/{name}/{f}.json").unlink()
        X.pack(tmp_path/"one", file)
        assert kaggle_mimir.find_resume(tmp_path/"one", session) == tmp_path/"one"/file
        go("two", "--resume", str(tmp_path/"one"/file))
    manifest = json.loads((tmp_path/"two/manifest.json").read_text())["packs"][name]
    wanted = set(K.needed(name)) | ({"nomem_s13"} if name == "A" else set())
    assert set(manifest["costs"]) == wanted and all(c["rate"] > 0 for c in manifest["costs"].values()) and (name != "B" or manifest["target_nodes"] in K.NODES)
    assert json.loads((tmp_path/f"two/costs_{name}.json").read_text()) == json.loads((tmp_path/f"one/costs_{name}.json").read_text())
    rows = [json.loads(f.read_bytes()) for f in sorted((tmp_path/"two"/name).glob("*.json"))]
    arms = {*K.ARMS[name], *K.PUBLIC.get(name, ()), *(() if name in K.RECORDED else (K.TARGET,))}
    assert len(rows) == 6 and all(set(r["runs"]) == arms and not r["drafts"] and not r["outputs"] for r in rows)
    monkeypatch.setattr(S, "known_targets", lambda: gold)
    monkeypatch.setattr(sys, "argv", ["x", str(tmp_path/"two"/file), "--out", str(tmp_path/"scored")])
    S.main()
    s = json.loads((tmp_path/"scored/scores.json").read_text())[name]
    assert s["next"].startswith("Gói chưa đủ") and s["verdicts"] == {}
    assert all(v["within_bound"] and not v["probabilities_differ"] for v in s["result"]["draws"].values()) and all(v["share"] == 1 for v in s["result"]["same_drafts"].values())
    assert set(s["result"]["draws"]) == {a for a, c in K.ARMS[name].items() if len(c.policies) > 1}
    assert len((tmp_path/"scored/per_round.jsonl").read_text().splitlines()) == sum(v["rounds"] for v in s["result"]["draws"].values())
    assert len((tmp_path/"scored/per_prompt.csv").read_text().splitlines()) == 1 + 6 * len(arms)
    verdict = S.verdicts(name, s["result"])       # evaluates every prediction once
    assert len(verdict) == dict(A=12, L=6, B=9, C=6)[name]


def test_the_session_is_launched_with_both_packages():
    import kaggle_mimir
    for n, packs in ((14, ("A", "L")), (15, ("B", "C"))):
        archive, _, driver, processes, scorer, folders = kaggle_mimir.SESSIONS[n]
        assert folders == packs and [x[1] for x in processes] == list(packs) and all(K.SESSION[x] == n and K.archive(x) == archive for x in packs)
        assert (ROOT/"scripts"/driver).is_file() and (ROOT/"scripts"/scorer).is_file()
    assert kaggle_mimir.ACCESS[14] == ["--pack", "access"] and 15 not in kaggle_mimir.ACCESS


SPEED = dict(
    A={"A1": 1., "A2": 1.98, "A3": 1.74, "A4": 1.04, "A5": 1.08, "A6": 1.75, "A7": 1.98, "A8": 1.94, "A9": 1.68, "A10": 1.77},
    L={K.TARGET: 1., K.SUFFIX: 1.5, K.RECYCLING: 1.7, "nomem": 1.85, "tuned_cost": 3.05, "select": 2.97, "select_bare": 2.72, "tuned_noisy": 2.7, "select_noisy": 2.95},
    B={"B1": 1., "B2": 1.02, "B3": .98, "B4": .985, "B5": .97, "B6": .97, "B7": .99, "B8": .98, "B9": .978, "B10": .967, "B11": .987},
    C={"C0": 1., "C1": .9, "C2": .985, "C3": .985, "C4": .987, "C5": .983, "C6": .996, "C7": .996, "C8": .996})


def fake(name, change=(), n=None, broken=""):
    prompts, rows, speed, state = K.workload(name)[0], [], SPEED[name] | dict(change), {}
    for i, (pid, d, _) in enumerate(prompts[:n]):
        runs = {}
        for a, v in speed.items():
            cfg, rounds = K.ARMS[name].get(a), []
            many = cfg is not None and len(cfg.policies) > 1
            for t in range(20 if cfg else 0):
                x = dict(offset=5 * t, draft=[1] * (5 if a != broken else 4), main_accepted=4, emitted=[1] * 5, q_packets=3)
                if many:
                    names = cfg.policies
                    totals, spread = state.setdefault(a, ([0.] * len(names), 0.))
                    V = [5 if k == "none" else 3 for k in names]
                    E = [5 if k == "none" else 1 for k in names]
                    x |= dict(policy=1, p=[round(y, 6) for y in L.probabilities(totals, spread, L.widest(cfg.call_ms))], V=V, replay_ms=1., wait_ms=0.) | (dict(E=E) if cfg.call_ms else {})
                    loss = L.losses(V, E, cfg.call_ms)
                    state[a] = [c + y for c, y in zip(totals, loss)], spread + (max(loss) - min(loss)) ** 2
                rounds.append(x)
            runs[a] = dict(tokens=[1] * 100, rounds=rounds, counts=dict(wall_ms=3000. / v * (1 + i % 7 / 50), draft_forwards=60 if cfg else 0, rounds=20, draft_ms=900., verify_ms=900., target_build_ms=2.))
        rows.append(dict(id=pid, dataset=d, outputs={}, drafts={}, runs=runs))
    return rows


@pytest.mark.parametrize("name,change,broken", [("A", {"A5": .95}, {"P199"}), ("A", {"A2": 1.7}, {"P200", "P207"}), ("L", {K.RECYCLING: 2.9}, {"P210", "P212"}),
                                                ("B", {"B7": 1.05}, {"P219", "P221"}), ("C", {"C6": .97}, {"P227"})])
def test_verdicts(name, change, broken):
    gold = {i: [1] * 100 for i, _, _ in K.workload(name)[0]}
    s = S.score(name, fake(name), gold)
    assert all(s["verdicts"].values()), s["verdicts"]
    text = S.markdown(name, s, dict(costs={k: dict(q_ms=30., rate=.05, p_ms=80.) for k in K.needed(name)}, target_nodes=16))
    assert S.TITLES[name] in text and "None" not in text
    assert {k for k, v in S.score(name, fake(name, change), gold)["verdicts"].items() if not v} == broken
    assert S.score(name, fake(name, n=40), gold)["verdicts"] == {}
