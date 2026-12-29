"""Scenario 9: policies on one shared memory, replay of a draft, the reference rule with frozen costs, the draw, sessions, scoring."""
from dataclasses import replace
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src"), str(ROOT/"tests")]

import ctypes as C  # noqa: E402
import frontier_e2e_core as F  # noqa: E402
import mimir_engine as M  # noqa: E402
import mimir_selection as L  # noqa: E402
from test_mimir import EOS, LIMIT, one_thread, setting  # noqa: E402,F401
from test_mimir6 import EASY  # noqa: E402

SOLO = {"fixed": M.Config(width=64), "bucket": M.Config("bucket", width=64, drafts=.25), "tuned": M.Config("tuned", width=64),
        "mimir": M.Config("mimir", width=64), "mimirx": M.Config("mimirx", width=64)}
COSTS = dict(q_ms=30., rate=.02)


def solo_calls(e, text, draft, horizon):
    """calls of a separate Engine for a draft, written with its Python interface"""
    i = n = 0
    while i < len(draft):
        paths = set(e.build((tuple(text) + tuple(draft[:i]))[-8:], None, horizon - i - 1, 0, {}))
        k = 1
        while i + k < len(draft) and tuple(draft[i:i + k]) in paths:
            k += 1
        e.learn(draft[i:i + k], None)
        i, n = i + k, n + 1
    return n


@pytest.mark.parametrize("noise", [0, 4])
def test_every_member_is_its_own_engine(setting, noise):  # noqa: F811
    _, _, prompts, gold, documents = setting
    s = L.Selection(M.SCENARIO9["select64_noise4" if noise else "select64"], EOS, 48, documents)
    assert s.K == (10 if noise else 5) and s.names[s.guide] == "tuned"
    own = [M.Engine(replace(SOLO[name.rstrip("+")], noise=noise if name.endswith("+") else 0), EOS, 48, documents) for name in s.names]
    rng, seen = np.random.default_rng(1), set()
    for pid, _, prompt in prompts:
        text, out = list(prompt), []
        s.start(prompt)
        for e in own:
            e.start(prompt)
        for _ in range(8):
            draft = (gold[pid][len(out):len(out) + 4] + rng.integers(0, 48, size=12).tolist())[:int(rng.integers(1, 17))]
            draft = draft[:next((i + 1 for i, t in enumerate(draft) if t in EOS), len(draft))]
            calls = (C.c_int * s.K)(*[-1] * s.K)
            s.lib.ms_replay(s.h, M.ints(draft), len(draft), 16, calls, (C.c_int * s.K)())
            expected = [solo_calls(e, text, draft, 16) for e in own]
            assert list(calls) == expected
            seen.add(tuple(expected))
            accepted = int(rng.integers(0, len(draft) + 1))
            emitted = tuple(draft[:accepted]) + (int(rng.integers(0, 47)),)
            accepted = next((i for i, (a, b) in enumerate(zip(draft, emitted)) if a != b), min(len(draft), len(emitted)))
            s.observe(draft, accepted, emitted)
            for e in own:
                e.observe(draft, accepted, emitted)
            text += emitted
            out += emitted
        s.finish(out)
        for e in own:
            e.finish(out)
    assert len(seen) > 10 and s.weights() == [w for e in own for w in e.weights()]


def decode(cfg, setting, costs=COSTS):  # noqa: F811
    q, p, prompts, gold, documents = setting
    e, state, out = L.make(cfg, EOS, 48, documents), L.rule(cfg, **costs), []
    with torch.inference_mode():
        for pid, _, prompt in prompts:
            out.append(M.run(q, p, prompt, e, EOS, LIMIT, state))
            assert out[-1]["tokens"] == gold[pid]
    return e, state, out


@pytest.mark.parametrize("rate", [.02, .05, .08, 1e-9])
def test_the_drawn_policy_never_changes_the_draft(setting, monkeypatch, rate):  # noqa: F811
    monkeypatch.setattr(F, "HAZARD_PRIOR", EASY)
    costs = COSTS | dict(rate=rate)
    _, state, alone = decode(M.SCENARIO9["tuned64_fc"], setting, costs)
    drafts = [[(r["draft"], r["emitted"]) for r in x["rounds"]] for x in alone]
    drawn = 0
    for name in ("select64", "select64_noise4"):
        e, ref, runs = decode(M.SCENARIO9[name], setting, costs)
        assert [[(r["draft"], r["emitted"]) for r in x["rounds"]] for x in runs] == drafts
        assert ref.w == pytest.approx(state.w, abs=1e-5) and ref.ybar == pytest.approx(state.ybar, abs=1e-12) and (ref.q_ms, ref.rate) == (state.q_ms, state.rate) == (30., rate)
        rounds = [(a, b) for x, y in zip(alone, runs) for a, b in zip(x["rounds"], y["rounds"])]
        for a, b in rounds:
            assert b["V"][e.guide] == a["q_packets"] and b["V"][b["policy"]] == b["q_packets"] and min(b["V"]) >= 1
        drawn = max(drawn, len({b["policy"] for _, b in rounds}))
        for x in runs:
            made = iter(x["calls"])
            for r in x["rounds"]:
                assert sum(next(made)[0] for _ in range(r["q_packets"])) == len(r["draft"])
        assert e.totals == [sum(v) for v in zip(*(b["V"] for _, b in rounds))]
        # replay of the whole run in a new decoder gives the logged calls and the same state
        new = L.make(M.SCENARIO9[name], EOS, 48, setting[4])
        for (_, _, prompt), x in zip(setting[2], runs):
            new.replay(prompt, x, F.DRAFT, LIMIT)
        assert new.weights() == e.weights() and (new.totals, new.spread, new.round) == (e.totals, e.spread, e.round)
    lengths = {len(d) for x in drafts for d, _ in x}
    assert drawn >= 6 and (len(lengths) > 3 or rate in (.08, 1e-9))
    assert rate != 1e-9 or max(lengths) == 16


def test_a_packet_is_cut_where_the_guide_stops(setting, monkeypatch):  # noqa: F811
    """With a guide that needs many calls and policies that need few, packets run past the stop and must be cut without a trace."""
    monkeypatch.setattr(F, "HAZARD_PRIOR", EASY)
    cuts, draft_round = [], F.draft_round

    def spy(q, cache, prefix, horizon, eos, sources, feedback, mode, policy, counts, *a, **k):
        learned = []
        learn = policy.learn
        monkeypatch.setattr(policy, "learn", lambda g, e: learned.append(tuple(g)) or learn(g, e), raising=False)
        out = draft_round(q, cache, prefix, horizon, eos, sources, feedback, mode, policy, counts, *a, **k)
        monkeypatch.setattr(policy, "learn", learn, raising=False)
        assert sum(learned, ()) == out[0]
        assert cache.get_seq_length() == len(prefix) + len(out[0]) - 1
        cuts.append(len(out[0]))
        return out
    monkeypatch.setattr(F, "draft_round", spy)
    _, _, runs = decode(M.SCENARIO9["select64"], setting, COSTS | dict(rate=.06))
    fewer = [r for x in runs for r in x["rounds"] if r["V"][r["policy"]] < r["V"][2]]
    assert fewer and cuts


def test_no_memory_has_one_token_per_call(setting):  # noqa: F811
    _, _, runs = decode(M.SCENARIO9["nomem"], setting, COSTS | dict(rate=1e-9))
    assert all(r["q_packets"] == len(r["draft"]) for x in runs for r in x["rounds"]) and all(c[1] == 0 for x in runs for c in x["calls"])


def test_the_draw():
    assert L.rate_of(5, 0) == pytest.approx(2 * math.sqrt(math.log(5)) / 15) and L.probabilities([3, 3, 3], 7) == [1/3] * 3
    p = L.probabilities([10, 0, 5], 100)
    g = 2 * math.sqrt(math.log(3) / (225 + 100))
    assert p[1] == max(p) and p[0] / p[1] == pytest.approx(math.exp(-10 * g)) and sum(p) == pytest.approx(1)
    # the bound holds on every sequence, for the calls averaged over the draw
    rng = np.random.default_rng(0)
    for trial in range(300):
        K = int(rng.integers(2, 11))
        best, totals, spread, mean = rng.integers(0, K), [0] * K, 0, 0.
        for t in range(int(rng.integers(1, 400))):
            V = rng.integers(1, 17, size=K)
            if trial % 3 == 0:                   # adversary: the likeliest policy pays most
                V = np.where(np.argsort(np.argsort(L.probabilities(totals, spread))) >= K - 1, 16, 1)
            elif trial % 3 == 1:
                V[best] = 1
            mean += float(np.dot(L.probabilities(totals, spread), V))
            totals, spread = [int(c + v) for c, v in zip(totals, V)], spread + int(V.max() - V.min()) ** 2
        assert mean - min(totals) <= L.bound(K, spread) + 1e-9


# ---- the Kaggle session
def test_session_checks_drafts_and_resumes(setting, tmp_path, monkeypatch):  # noqa: F811
    import kaggle_mimir as K
    import mimir_scenario9 as Z
    import mimir_session as X
    q, p, prompts, gold, documents = setting
    monkeypatch.setattr(F, "HAZARD_PRIOR", EASY)

    def go(folder, left):
        return Z.experiment(tmp_path/folder, prompts, documents[:26], EOS, q, p, LIMIT, left, tmp_path/"build", COSTS)
    with torch.inference_mode():
        (tmp_path/"whole").mkdir(), (tmp_path/"cut").mkdir()
        costs = Z.calibrate(tmp_path/"whole", prompts[:3], documents[:26], EOS, q, p, LIMIT, skip=1)
        assert costs["q_ms"] > 0 and costs["rate"] > 0 and Z.calibrate(tmp_path/"whole", None, None, EOS, q, p, LIMIT) == costs
        assert go("whole", lambda: 1e9)
        left = iter([1e9] * 4 + [0.] * 99)
        assert not go("cut", lambda: next(left))
        for f in ("whole", "cut"):
            (tmp_path/f/"manifest.json").write_text(json.dumps(dict(setting="scenario9", revision="r", costs=COSTS)))
        X.pack(tmp_path/"cut", Z.ARCHIVE)
        assert K.find_resume(tmp_path/"cut", 12) == tmp_path/"cut/mimir_session12.zip"
        X.restore(tmp_path/"new", tmp_path/"cut/mimir_session12.zip", (Z.PHASE, "costs.json"))
        assert go("new", lambda: 1e9)
    one, two = ([json.loads(f.read_bytes()) for f in sorted((tmp_path/f/Z.PHASE).glob("*.json"))] for f in ("whole", "new"))
    for a, b, (pid, _, _) in zip(one, two, prompts, strict=True):
        assert set(a["runs"]) == {X.TARGET, Z.SUFFIX, Z.SUFFIX_NOISE, *M.SCENARIO9} and len(a["runs"]) == 10
        assert all(r["tokens"] == gold[pid] for r in b["runs"].values()) and not a["drafts"] and not b["drafts"] and a["weights"] == b["weights"]
        for arm in (Z.MIMIR, "select64_noise4"):
            keys = ("draft", "policy", "p", "V")
            assert [[r[k] for k in keys] for r in a["runs"][arm]["rounds"]] == [[r[k] for k in keys] for r in b["runs"][arm]["rounds"]]
    run = subprocess.run([sys.executable, str(ROOT/"scripts/mimir_score9.py"), str(tmp_path/"new"), "--out", str(tmp_path/"scored")], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    s = json.loads((tmp_path/"scored/scores.json").read_text())
    x = s["result"]
    assert s["next"].startswith("Phiên chưa đủ") and s["verdicts"] == {} and all(v["share"] == 1 for v in x["same_drafts"].values())
    assert x["guide_calls"]["difference_pct"] == 0 and all(v["within_bound"] and not v["probabilities_differ"] for v in x["selection"].values())
    rounds = [json.loads(line) for line in (tmp_path/"scored/per_round.jsonl").read_text().splitlines()]
    assert len(rounds) == sum(v["rounds"] for v in x["selection"].values())
    assert "store+4 useless" in (tmp_path/"scored/per_prompt.csv").read_text() and "Bốn nguồn vô ích" in (tmp_path/"scored/report.md").read_text()


def test_workload_and_useless_pairs():
    import mimir_scenario9 as Z
    prompts, outside, documents, eos, _ = Z.workload()
    assert len(prompts) == 300 and len(documents) == 6032 and [d for _, d, _ in outside[Z.SKIP:]].count("mbpp") >= 1
    docs = [list(range(100 * k, 100 * k + 30)) for k in range(1, 4)]
    everything = list(Z.useless_pairs(docs, share=1))
    assert len(everything) == 4 * 3 * 29 and all(len(s) <= 9 and s[:-1] == list(range(s[0], s[0] + len(s) - 1)) and s[-1] // 100 == s[0] // 100 for s in everything)
    assert len(list(Z.useless_pairs(docs))) == len(everything) // 4
    # the same draws as the sources inside the engines: only policies with the sources see these tokens
    e = M.Engine(replace(M.Config("tuned", width=64), noise=4), {9999}, 10000, [docs[0]])
    e.start([1, 2])
    first = {s[-1] for s in Z.useless_pairs([docs[0]], share=1) if s[-2] == 110}
    assert first <= {p[0] for p in e.build((108, 109, 110), None, 1, 0, {})}


def test_verdicts():
    import mimir_scenario9 as Z
    import mimir_score9 as S
    prompts, *_ = Z.workload()
    ms = {"target_ar": 6300., Z.SUFFIX: 3200., Z.SUFFIX_NOISE: 3300., "nomem": 3500., "tuned64_fc": 1960., "mimir64_fc": 1955., "select64": 1980., "tuned64_fc_noise4": 2130., "mimir64_fc_noise4": 1990.,
          "select64_noise4": 1990.}
    calls = {"nomem": 90, "tuned64_fc": 60, "mimir64_fc": 60, "select64": 59, "tuned64_fc_noise4": 70, "mimir64_fc_noise4": 61, "select64_noise4": 59}

    def fake(ms, V=(4, 4, 3, 3, 3), n=300):
        rows, totals, spread = [], {a: [0] * k for a, k in ((Z.MIMIR, 5), ("select64_noise4", 10))}, {Z.MIMIR: 0, "select64_noise4": 0}
        for i, (pid, d, _) in enumerate(prompts[:n]):
            runs = {}
            for a in ms:
                rounds = [dict(offset=5 * t, draft=[1] * 5, main_accepted=4, q_packets=3) for t in range(20)]
                for x in rounds if a in totals else ():
                    v = list(V) if a == Z.MIMIR else [5, 5, 4, 3, 3, *V]
                    x.update(policy=3, p=[round(y, 6) for y in L.probabilities(totals[a], spread[a])], V=v, replay_ms=1., wait_ms=0.)
                    totals[a], spread[a] = [c + y for c, y in zip(totals[a], v)], spread[a] + (max(v) - min(v)) ** 2
                runs[a] = dict(tokens=[1] * 100, rounds=rounds, counts=dict(wall_ms=ms[a] * (1 + i % 7 / 50), draft_forwards=calls.get(a, 0), rounds=20, draft_ms=900., verify_ms=900.))
            rows.append(dict(id=pid, dataset=d, outputs={}, drafts={}, runs=runs))
        return rows
    s = S.score(fake(ms))
    assert s["verdicts"] == {f"P{i}": True for i in range(178, 190)}, s
    assert s["result"]["selection"][Z.MIMIR]["above_best_pct"]["made"] == 0 and "reference rule" in S.markdown(s, dict(costs=COSTS))
    for change, broken in (({"select64": 2100.}, {"P178"}), ({"tuned64_fc_noise4": 2000.}, {"P182"}), ({Z.SUFFIX: 2700.}, {"P183"}), ({"nomem": 2500.}, {"P184"})):
        got = S.score(fake(ms | change))["verdicts"]
        assert {k for k, v in got.items() if not v} == broken, (change, got)
    assert S.score(fake(ms, n=40))["verdicts"] == {}
    bad = fake(ms)
    bad[0]["runs"][Z.MIMIR]["rounds"][1]["p"] = [.2] * 5
    bad[0]["runs"][Z.MIMIR]["rounds"][2]["p"] = [1., 0., 0., 0., 0.]
    assert "Kiểm code" in S.score(bad)["next"]


def test_the_session_program_from_start_to_zip(setting, tmp_path, monkeypatch):  # noqa: F811
    """main() itself, with tiny models where it would load the real ones; then a resume from its ZIP"""
    import device_profile
    import huggingface_hub
    import mimir_scenario9 as Z
    import suffix_lab.runtime as R
    q, p, prompts, gold, documents = setting
    outside = [(f"out{i}", "x", t[1:] + t[:1]) for i, (_, _, t) in enumerate(prompts[:5])]
    monkeypatch.setattr(Z, "workload", lambda: (prompts, outside, documents[:26], EOS, {"Qwen/Qwen2.5-1.5B-Instruct": "a", "Qwen/Qwen2.5-7B-Instruct": "b"}))
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *a, **k: "nowhere")
    monkeypatch.setattr(device_profile, "check", lambda torch: ["T4", "T4"])
    monkeypatch.setattr(R, "load_model", lambda *a, **k: q)
    monkeypatch.setattr(R, "load_target", lambda *a, **k: (p, "fp16", None))
    monkeypatch.setattr(Z, "LIMIT", LIMIT)

    def go(folder, *more):
        monkeypatch.setattr(sys, "argv", ["x", "--output", str(tmp_path/folder), "--revision", "r", *more])
        Z.main()
    go("one")
    manifest = json.loads((tmp_path/"one/manifest.json").read_text())
    assert set(manifest["costs"]) == {"q_ms", "rate"} and "driver" in manifest["machine"] and len(manifest["arms"]) == 10 and manifest["guide"] == "tuned"
    for f in ("004", "005"):
        (tmp_path/f"one/scenario9/{f}.json").unlink()
    import mimir_session as X
    X.pack(tmp_path/"one", Z.ARCHIVE)
    go("two", "--resume", str(tmp_path/"one"/Z.ARCHIVE))
    assert json.loads((tmp_path/"two/costs.json").read_text()) == json.loads((tmp_path/"one/costs.json").read_text())
    rows = [json.loads(f.read_bytes()) for f in sorted((tmp_path/"two/scenario9").glob("*.json"))]
    assert len(rows) == 6 and all(x["tokens"] == gold[r["id"]] for r in rows for x in r["runs"].values()) and (tmp_path/"two"/Z.ARCHIVE).is_file()
