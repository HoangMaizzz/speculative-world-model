"""Session 13: constants per arm, the store without the overlapping texts, the program from start to resume, scoring."""
import json
from pathlib import Path
import subprocess
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src"), str(ROOT/"tests")]

import frontier_e2e_core as F  # noqa: E402
import mimir_scenario9b as Z  # noqa: E402
import mimir_score9b as S  # noqa: E402
import mimir_selection as L  # noqa: E402
import mimir_session as X  # noqa: E402
from test_mimir import EOS, LIMIT, one_thread, setting  # noqa: E402,F401
from test_mimir6 import EASY  # noqa: E402

COSTS = dict(guide20=dict(q_ms=30., rate=.05), guide80=dict(q_ms=30., rate=.02), nomem=dict(q_ms=30., rate=.01))


def test_workload_and_overlap():
    import csv
    import mimir_scenario9
    prompts, outside, documents, overlap, eos, _ = Z.workload()
    assert outside[:20] == mimir_scenario9.workload()[1] and len(outside) == 80 and all([d for _, d, _ in outside].count(x) == 20 for x in {d for _, d, _ in outside})
    with (ROOT/"experiments/cpu_2026_12_22/near_duplicates.csv").open() as f:
        near = {r["match"] for r in csv.DictReader(f) if r["eval"] == "holdout_mixed" and float(r["jaccard"]) > .2}
    assert near == set(Z.OVERLAP) and len(overlap) == 7
    texts = []

    class Fake:
        def __init__(self, cfg, eos, vocab, documents):
            texts.append(documents)
    with pytest.MonkeyPatch.context() as m:
        m.setattr(L, "make", Fake)
        for name in ("select64", "select64_dedup"):
            Z.build(Z.ARMS[name], eos, 1, documents, overlap)
    assert len(texts[0]) == 6032 and len(texts[1]) == 6025 and texts[1] == [d for i, d in enumerate(documents) if i not in overlap]


def test_each_arm_has_its_own_stop_rule():
    rules = {a: Z.stop_rule(c, COSTS) for a, c in Z.ARMS.items()}
    assert {a: (r.mode, r.rate) for a, r in rules.items() if Z.ARMS[a].costs} == dict(nomem_own=("fixedcost", .01), select64=("reference", .05), select64_cal80=("reference", .02), select64_dedup=("reference", .05))
    assert all(type(rules[a]) is F.Handoff and rules[a].mode == "cost" for a in ("tuned64_cost", "mimir64_cost", "mimirx64_cost"))
    # the fault of session 12: a call worth over one token ends every draft without memory after one token; its own constants do not
    for worth, long in ((2.07, False), (.66, True)):
        state = Z.stop_rule(Z.ARMS["nomem_own"], dict(nomem=dict(q_ms=35., rate=worth / 35)))
        state.start_round()
        state.ybar = 1.
        state.add_token((-.01, 5., .05))            # a confident token
        assert state.keep_drafting() == long


def test_the_program_from_start_to_resume(setting, tmp_path, monkeypatch):  # noqa: F811
    import device_profile
    import huggingface_hub
    import kaggle_mimir as K
    import suffix_lab.runtime as R
    q, p, prompts, gold, documents = setting
    monkeypatch.setattr(F, "HAZARD_PRIOR", EASY)
    outside = [(f"out{i}", "x", t[1:] + t[:1]) for i, (_, _, t) in enumerate(prompts[:6])]
    monkeypatch.setattr(Z, "workload", lambda: (prompts, outside, documents[:26], {3, 20}, EOS, {"Qwen/Qwen2.5-1.5B-Instruct": "a", "Qwen/Qwen2.5-7B-Instruct": "b"}))
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *a, **k: "nowhere")
    monkeypatch.setattr(device_profile, "check", lambda torch: ["T4", "T4"])
    monkeypatch.setattr(R, "load_model", lambda *a, **k: q)
    monkeypatch.setattr(R, "load_target", lambda *a, **k: (p, "fp16", None))
    monkeypatch.setattr(Z, "LIMIT", LIMIT)
    calibrate = Z.calibrate

    def short(*a, **k):
        costs = calibrate(*a, sizes=(3, 6), skip=1)
        assert [costs[n]["prompts"] for n in ("guide20", "guide80", "nomem")] == [2, 5, 2] and all(costs[n]["rate"] > 0 for n in ("guide20", "guide80", "nomem"))
        return costs
    monkeypatch.setattr(Z, "calibrate", short)

    def go(folder, *more):
        monkeypatch.setattr(sys, "argv", ["x", "--output", str(tmp_path/folder), "--revision", "r", *more])
        Z.main()
    with torch.inference_mode():
        go("one")
        manifest = json.loads((tmp_path/"one/manifest.json").read_text())
        assert set(manifest["costs"]) == {"guide20", "guide80", "nomem"} and len(manifest["arms"]) == 9 and manifest["arms"]["select64_dedup"]["drop"]
        for f in ("004", "005"):
            (tmp_path/f"one/scenario9b/{f}.json").unlink()
        X.pack(tmp_path/"one", Z.ARCHIVE)
        assert K.find_resume(tmp_path/"one", 13) == tmp_path/"one"/Z.ARCHIVE
        go("two", "--resume", str(tmp_path/"one"/Z.ARCHIVE))
    assert json.loads((tmp_path/"two/costs.json").read_text()) == json.loads((tmp_path/"one/costs.json").read_text())
    rows = [json.loads(f.read_bytes()) for f in sorted((tmp_path/"two/scenario9b").glob("*.json"))]
    assert len(rows) == 6 and all(set(r["runs"]) == set(S.ORDER) for r in rows) and all(x["tokens"] == gold[r["id"]] for r in rows for x in r["runs"].values())
    run = subprocess.run([sys.executable, str(ROOT/"scripts/mimir_score9b.py"), str(tmp_path/"two"/Z.ARCHIVE), "--out", str(tmp_path/"scored")], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    s = json.loads((tmp_path/"scored/scores.json").read_text())
    assert s["next"].startswith("Phiên chưa đủ") and all(v["within_bound"] and not v["probabilities_differ"] for v in s["result"]["selection"].values())
    assert "store without 7 texts" in (tmp_path/"scored/per_prompt.csv").read_text()
    assert len((tmp_path/"scored/per_round.jsonl").read_text().splitlines()) == sum(v["rounds"] for v in s["result"]["selection"].values())


def test_verdicts():
    prompts = Z.workload()[0]
    ms = {S.TARGET: 6270., S.SUFFIX: 3195., S.NOMEM: 4700., S.OURS: 2008., S.CAL80: 1990., S.DEDUP: 2012., S.TUNED: 1960., S.LEARNED: 1955., S.SCORED: 1945.}

    def fake(change=(), calls=60, n=300):
        rows, totals, spread, m = [], [0] * 5, 0, ms | dict(change)
        for i, (pid, d, _) in enumerate(prompts[:n]):
            rounds = []
            for t in range(20):
                v = [4, 4, 3, 3, 3]
                rounds.append(dict(offset=5 * t, draft=[1] * 5, main_accepted=4, q_packets=3, policy=2, p=[round(y, 6) for y in L.probabilities(totals, spread)], V=v, replay_ms=1., wait_ms=0.))
                totals, spread = [c + y for c, y in zip(totals, v)], spread + 1
            runs = {a: dict(tokens=[1] * 100, rounds=rounds, counts=dict(wall_ms=m[a] * (1 + i % 7 / 50), draft_forwards=0 if a in (S.TARGET, S.SUFFIX) else calls if a == S.DEDUP else 60,
                                                                      rounds=20, draft_ms=900., verify_ms=900.)) for a in m}
            rows.append(dict(id=pid, dataset=d, outputs={}, drafts={}, runs=runs))
        return rows
    s = S.score(fake())
    assert s["verdicts"] == {f"P{i}": True for i in (*range(165, 169), *range(190, 198))}, s["verdicts"]
    assert "phần còn lại của kịch bản 9" in S.markdown(s, dict(costs={k: v | dict(prompts=16) for k, v in COSTS.items()}))
    for change, broken in (({S.NOMEM: 5400.}, {"P190", "P191"}), ({S.CAL80: 2100.}, {"P194"}), ({S.DEDUP: 2050.}, {"P196"}), ({S.LEARNED: 1850.}, {"P165", "P167"}), ({S.SCORED: 1980.}, {"P166"})):
        assert {k for k, v in S.score(fake(change))["verdicts"].items() if not v} == broken, change
    assert {k for k, v in S.score(fake(calls=62))["verdicts"].items() if not v} == {"P192"}
    assert S.score(fake(n=40))["verdicts"] == {}
