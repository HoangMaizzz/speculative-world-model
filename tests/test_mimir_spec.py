"""MimirDraft session 4: the second half of Spec-Bench, run alone and scored together with the first."""
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src"), str(ROOT/"tests")]

import kaggle_mimir as K  # noqa: E402
import mimir_engine as M  # noqa: E402
import mimir_score as S  # noqa: E402
import mimir_score_spec as S4  # noqa: E402
import mimir_session as X  # noqa: E402
import mimir_session3 as X3  # noqa: E402
from test_mimir import DEV, EOS, LIMIT, one_thread, setting  # noqa: E402,F401


def known():
    with ZipFile(ROOT/"experiments/specbench/specbench_checkpoint.zip") as z:
        rows = [json.loads(z.read(n)) for n in z.namelist() if n.startswith("rows/")]
    return {(int(r["question_id"]), int(r["turn"])): r["prompt_tokens"] for r in rows}


def test_the_halves_are_the_whole_benchmark():
    one, two = X3.spec_questions(1), X3.spec_questions(2)
    assert one == X3.spec_questions() and len({n for n, _, _ in one + two}) == 480
    assert set(Counter(g for _, g, _ in one + two).values()) == {80}
    assert [n for n, g, _ in two if g == "mt"] == [k + i for k in range(81, 161, 10) for i in range(5, 10)]


def test_second_half_requests():
    stored = known()
    text = {t: n for n, _, t in X3.spec_questions(2)}
    prompts = X3.spec_prompts(lambda t: stored.get((text[t], 1), [1, 2, 3]), 2)
    order = [i for i, _, _ in prompts]
    assert len(order) == 280 == len(set(order)) and Counter(g for _, g, _ in prompts)["mt"] == 80
    for n, g, _ in X3.spec_questions(2):
        if g == "mt":
            at = order.index(f"{n}:1")
            assert order[at + 1] == f"{n}:2" and prompts[at + 1][2] == stored[n, 2] and prompts[at][2] == stored[n, 1]
    first = {json.loads(ZipFile(S4.FIRST).read(f"spec/{i:03d}.json"))["id"] for i in (0, 279)}
    assert not first & set(order)


def test_the_first_test_of_a_part_stops_on_errors(setting, tmp_path, monkeypatch):  # noqa: F811
    q, p, prompts, gold, documents = setting
    monkeypatch.setattr(M, "SPEC", {k: replace(v, stop="") for k, v in M.SPEC.items()})
    seen = []
    monkeypatch.setattr(X3, "phase", lambda out, name, *a, **k: seen.append((name, k["fatal"], k["archive"])) or X.phase(out, name, *a, **k))
    spec = [(f"{i//2}:{i%2+1}", "mt", t) for i, (_, _, t) in enumerate(prompts)]
    archive = X3.PARTS[2][0]
    with torch.inference_mode():
        assert X3.experiment(tmp_path, dict(spec=spec), dict(spec=documents), EOS, DEV, q, p, LIMIT, lambda: 1e9, archive)
    assert seen == [("spec", True, "mimir_session4.zip")]
    (tmp_path/"manifest.json").write_text("{}")
    X.pack(tmp_path, archive)
    assert K.find_resume(tmp_path, 4) == tmp_path/archive and K.SESSIONS[4][0] == archive and K.SESSIONS[4][3] == (["--part", "2"],)
    rows = S.load(tmp_path/archive, ("spec",))[0]["spec"]
    assert len(rows) == 6 and all(r["runs"][a]["tokens"] == gold[prompts[i][0]] for i, r in enumerate(rows) for a in r["runs"])
    part = S4.score([], rows)
    assert part["verdicts"] == {} and "all480" not in part and "Chưa đủ câu" in S4.markdown(part)


def test_scoring_the_two_halves():
    first = S.load(S4.FIRST, ("spec",))[0]["spec"]
    new = [dict(r, id="9" + r["id"]) for r in first]         # a copy of the first half stands in for the second
    s = S4.score(first, new)
    assert s["verdicts"] == dict(P136=True, P137=True, P138=True, P139=True, P140=True)
    old = json.loads((ROOT/"experiments/mimir_session3/scores.json").read_text())["spec"]["ratios"]
    assert s["first"]["ratios"] == old and s["new"]["ratios"] == old
    a, b = s["all480"]["ratios"]["all"]["fixed32"], old["all"]["fixed32"]
    assert a[0] == b[0] and (a[2] - a[1]) < .8 * (b[2] - b[1])
    assert len(S4.markdown(s).split("## Cả 480 câu")) == 2
    slow = [dict(r, runs={**r["runs"], "mimir64": dict(r["runs"]["mimir64"], counts=dict(r["runs"]["mimir64"]["counts"], wall_ms=1.1 * r["runs"]["mimir64"]["counts"]["wall_ms"]))}) for r in new]
    v = S4.score(first, slow)["verdicts"]
    assert not v["P136"] and not v["P137"] and not v["P138"]
    with pytest.raises(AssertionError):
        S4.score(first, first)
