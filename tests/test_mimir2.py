"""MimirDraft session 2: separate stores, freezing, the switch stream, resume across phases, scoring."""
from dataclasses import replace
import csv
import gzip
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src"), str(ROOT/"tests")]

import kaggle_mimir as K  # noqa: E402
import mimir_engine as M  # noqa: E402
import mimir_score as S  # noqa: E402
import mimir_score2 as S2  # noqa: E402
import mimir_session as X  # noqa: E402
import mimir_session2 as X2  # noqa: E402
from test_mimir import DEV, EOS, LIMIT, one_thread, setting  # noqa: E402,F401


def test_frozen_arm_learns_exactly_the_set_number_of_requests(setting):  # noqa: F811
    q, p, prompts, gold, documents = setting
    parts = (documents[:15], documents[15:])
    always, frozen = (M.Engine(replace(M.SWITCH["mimir64_continual"], freeze=k), EOS, 48, parts) for k in (0, 2))
    seen = []
    with torch.inference_mode():
        for pid, _, prompt in prompts[:4]:
            a, b = (M.run(q, p, prompt, e, EOS, LIMIT) for e in (always, frozen))
            assert a["tokens"] == b["tokens"] == gold[pid] and [r["draft"] for r in a["rounds"]] == [r["draft"] for r in b["rounds"]]
            seen.append((always.weights(), frozen.weights()))
    assert len(seen[0][0]) == 5 * 8 * 4 + 5 + 5 * 9        # request, two stores, rejected drafts, old drafts
    assert seen[1][0] == seen[1][1] == seen[2][1] == seen[3][1] and seen[1][0] != seen[2][0] != seen[3][0]


def test_every_store_receives_the_outputs():
    text, out = list(range(1, 9)), [20, 21, 22, 23]
    e = M.Engine(replace(M.SWITCH["fixed64"], store=.5), EOS, 48, ([text], [text[::-1]]))
    e.start([40, 41])
    assert e.build(out[:1], None, 3, 0, None) == []
    assert (2,) in e.build([1], None, 3, 0, None) and (7,) in e.build([8], None, 3, 0, None)
    e.finish(out)
    assert (21, 22, 23) in e.build(out[:1], None, 3, 0, None)


def test_workload_and_order_are_those_of_the_replay():
    work, pairs, targets, weights = X2.workload()
    assert {k: len(v[0]) for k, v in work.items()} == dict(code=200, switch=200, llama=200) and len(weights) == 168
    switch = [(i, d) for i, d, _ in work["switch"][0]]
    assert len(set(switch)) == 200
    for b, names in enumerate(({"math500", "gsm8k"}, {"humaneval", "mbpp"}) * 2):
        assert {d for _, d in switch[50*b:50*(b+1)]} == names
    code = {i for i, _, _ in work["code"][0]}
    assert all(i in (targets if d in ("math500", "gsm8k") else code) for i, d in switch)
    names = [i for i, _, _ in X.workload()[0]] + [i for i, _, _ in work["code"][0]]
    with gzip.open(ROOT/"experiments/recall_2026_12_24/per_prompt_calls.csv.gz", "rt") as f:
        replayed = [int(r["prompt"]) for r in csv.DictReader(f) if r["run"] == "t3_1" and r["arm"] == "continual"]
    assert [names[i] for i in replayed] == [i for i, _ in switch]
    assert set(pairs) == {"qwen", "llama"} and X2.pack is X.pack
    from model_families import FAMILIES
    assert all(set(m) == {FAMILIES[k]["drafter"], FAMILIES[k]["target"]} for k, (m, _) in pairs.items())


def test_session_resumes_across_phases_and_scores(setting, tmp_path, monkeypatch):  # noqa: F811
    q, p, prompts, gold, documents = setting
    monkeypatch.setattr(M, "SPEED", {k: replace(v, stop="") for k, v in M.SPEED.items()})     # no clock in any decision: runs repeat exactly
    monkeypatch.setattr(M, "SWITCH", {k: replace(v, freeze=2 if v.freeze else 0) for k, v in M.SWITCH.items()})
    monkeypatch.setattr(S2, "BLOCK", 2)
    monkeypatch.setattr(S2, "FULL", 6)
    math = [("m:%d" % i, "m", t) for i, (_, _, t) in enumerate(prompts[:3])]
    work = dict(code=(prompts, documents), switch=(math + prompts[3:], (documents[:15], documents[15:])), llama=(prompts, documents))
    targets = {pid: gold[prompts[i][0]] for i, (pid, _, _) in enumerate(math)}

    def go(folder, pair, left):
        return X2.experiment(tmp_path/folder, pair, work, EOS, targets, DEV, q, p, LIMIT, left)
    with torch.inference_mode():
        assert go("whole", "qwen", lambda: 1e9) and go("whole", "llama", lambda: 1e9)
        for stop in (3, 7):             # the budget ends inside `code`, then inside `switch` after freezing
            left = iter([1e9] * stop + [0.] * 99)
            assert not go("cut", "qwen", lambda: next(left))
        (tmp_path/"cut/manifest.json").write_text("{}")
        assert len(list((tmp_path/"cut/switch").glob("*.json"))) == 3       # one of the seven answers goes to the progress line of `code`
        X.pack(tmp_path/"cut", X2.ARCHIVE)
        assert K.find_resume(tmp_path/"cut", 2) == tmp_path/"cut"/X2.ARCHIVE
        X.restore(tmp_path/"new", tmp_path/"cut"/X2.ARCHIVE, ["code", "switch", "llama"])
        assert go("new", "qwen", lambda: 1e9) and go("new", "llama", lambda: 1e9)
    (tmp_path/"whole/manifest.json").write_text("{}")
    one, two = (S.load(tmp_path/f, S2.NAMES)[0] for f in ("whole", "new"))
    keep = lambda row: {a: ([r["draft"] for r in x["rounds"]], x.get("calls"), x["tokens"]) for a, x in row["runs"].items()}  # noqa: E731
    for name in S2.NAMES:
        assert len(one[name]) == 6
        assert [r["weights"] for r in one[name]] == [r["weights"] for r in two[name]] and [keep(r) for r in one[name]] == [keep(r) for r in two[name]]
    result, known = S2.score(two, targets)
    assert set(result["verdicts"]) == {"P111", *(f"P{i}" for i in range(117, 126))} and result["verdicts"]["P124"]
    assert result["switch"]["same_drafts_in_all_arms"] == 6 and result["switch"]["table"]["mimir64_continual"]["same_output_as_target"] == 6
    assert result["llama"]["table"]["mimir64"]["same_output_as_target"] == 6 and "Test 3" in S2.markdown(result)
    S.export(two, tmp_path, known)
    lines = (tmp_path/"per_prompt.csv").read_text().splitlines()
    assert len(lines) == 1 + 6 * 10 + 6 * 3 + 6 * 10 and all(row.split(",")[6] == "True" for row in lines[1:])
    part = dict(code=two["code"], switch=two["switch"][:3], llama=[])
    assert set(S2.score(part, targets)[0]["verdicts"]) == {"P117", "P118", "P121", "P123"}
    assert S2.markdown(S2.score(dict(code=two["code"][:3], switch=[], llama=[]))[0])


def test_scores_read_the_right_direction():
    rng = np.random.default_rng(0)

    def row(i, ms, calls):
        return dict(id=str(i), dataset="ab"[i % 2], outputs={}, drafts={}, order=list(ms), weights={},
                    runs={a: dict(tokens=[1] * 100, counts=dict(wall_ms=ms[a] * rng.uniform(.99, 1.01), draft_forwards=calls[a], rounds=10)) for a in ms})
    ms = {S.TARGET: 6000, **dict.fromkeys(M.SPEED, 2000), "fixed32": 2200, "mimir64": 1900}
    calls = {S.TARGET: 0, **dict.fromkeys(M.SPEED, 30), "mimir64": 27}
    code = [row(i, ms, calls) for i in range(200)]
    llama = [row(i, dict(ms, bucket64_drafts=1900), calls) for i in range(200)]
    switch = [row(i, dict(fixed64=2500, mimir64_frozen50=2400, mimir64_continual=2300), dict(fixed64=45, mimir64_frozen50=47 if i >= 50 else 40, mimir64_continual=40)) for i in range(200)]
    s = S2.score(dict(code=code, llama=llama, switch=switch), {str(i): [1] * 100 for i in range(200)})[0]
    assert s["verdicts"] == dict(P111=True, P117=True, P118=True, P119=True, P120=True, P121=True, P122=False, P123=True, P124=True, P125=True)
    assert s["switch"]["calls_per_100_by_block"]["mimir64_frozen50"] == [40, 47, 47, 47] and "P122" in s["next"]
    assert s["switch"]["drafter_calls_saved_pct"]["mimir64_continual vs mimir64_frozen50"][0] == pytest.approx(100 * 7 / 47, abs=.01)
    code[0]["outputs"]["mimir64"] = dict(reference_minus_other=.5)
    s = S2.score(dict(code=code[:9], llama=[], switch=[]), {})[0]
    assert s["verdicts"] == dict(P124=False) and "kiểm code" in s["next"]


def test_llama_and_math_share_ids_but_not_targets(tmp_path):
    run = lambda t: {a: dict(tokens=t, counts=dict(wall_ms=1.), calls=[], rounds=[]) for a in (S.TARGET, "fixed32")}  # noqa: E731
    row = dict(id="math500:1", dataset="m", order=[S.TARGET, "fixed32"], outputs={}, drafts={}, runs=run([7, 8]))
    S.export(dict(llama=[row]), tmp_path, {"math500:1": [1, 2]})
    assert all(json.loads(line.split(",")[6].lower()) for line in (tmp_path/"per_prompt.csv").read_text().splitlines()[1:])


@pytest.mark.parametrize("codes,runs,ends", [([0, 0, 0], 4, None), ([1], 1, "download"), ([0, 3], 3, None), ([0, 1], 3, 1), ([0, 0, 3], 4, None)])
def test_launcher_checks_access_first_and_keeps_partial_results(codes, runs, ends, tmp_path, monkeypatch):
    calls, left = [], iter(codes)

    def stream(command, *, cwd, env, log_path):
        calls.append(command)
        if "mimir_score2.py" in command[2]:
            return 0
        if "access" not in command:
            (tmp_path/"mimir_s2/manifest.json").write_text("{}")
        return next(left)
    old = tmp_path/"input/x"
    (old/"switch").mkdir(parents=True)
    (old/"manifest.json").write_text("{}")
    monkeypatch.setattr(K, "run_streamed", stream)
    monkeypatch.setattr(K, "check_gpus", lambda: None)
    monkeypatch.setattr(K, "prepare", lambda *a: ("python", {}))
    monkeypatch.setattr(K.subprocess, "check_output", lambda *a, **k: "r\n")
    monkeypatch.setattr(sys, "argv", ["x", "--revision", "r", "--session", "2", "--resume", str(tmp_path/"input"), "--output-root", str(tmp_path)])
    if ends is None:
        K.main()
    else:
        with pytest.raises(SystemExit) as stop:
            K.main()
        assert str(ends) in str(stop.value)
    assert len(calls) == runs and "access" in calls[0]
    if runs > 1:
        assert "qwen" in calls[1] and str(old) in calls[1] and "score2" in calls[-1][2] and (tmp_path/"mimir_s2"/X2.ARCHIVE).is_file()
    if runs == 4:
        assert "llama" in calls[2] and "--resume" not in calls[2]
