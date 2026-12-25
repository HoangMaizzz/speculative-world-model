"""MimirDraft session 3: held-out prompts, Spec-Bench requests, Token Recycling state across a pause, scoring."""
from dataclasses import replace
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
import mimir_score3 as S3  # noqa: E402
import mimir_session as X  # noqa: E402
import mimir_session3 as X3  # noqa: E402
from test_mimir import DEV, EOS, LIMIT, one_thread, setting  # noqa: E402,F401


def test_holdout_is_disjoint_from_everything_learned_or_stored():
    prompts, documents, eos, models, weights = X3.workload()
    ids = {i for i, _, _ in prompts}
    assert len(ids) == 300 and {k: len(v) for k, v in documents.items()} == dict(holdout=6032, spec=3016) and len(weights) == 168
    main = {i for i, _, _ in X.workload()[0]} | {i for i, _, _ in __import__("mimir_session2").workload()[0]["code"][0]}
    assert len(main) == 400 and not ids & main
    assert models == X.workload()[3] and eos == X.workload()[2]
    assert np.allclose(M.Engine(M.HOLDOUT["mimir64_mixfrozen"], eos, 151936, [], weights).weights(), weights)
    assert weights != json.loads((ROOT/"configs/mimir_dev_weights.json").read_text())["weights"]


def test_spec_requests():
    chosen = X3.spec_questions()
    mt = [n for n, g, _ in chosen if g == "mt"]
    assert mt == [k + i for k in range(81, 161, 10) for i in range(5)]
    assert [n for n, g, _ in chosen if g == "rag"] == list(range(481, 521))
    from zipfile import ZipFile
    with ZipFile(ROOT/"experiments/specbench/specbench_checkpoint.zip") as z:
        rows = [json.loads(z.read(n)) for n in z.namelist() if n.startswith("rows/")]
    known = {str(r["question_id"]): r["prompt_tokens"] for r in rows if int(r["turn"]) == 1}
    text = {t: str(n) for n, _, t in chosen}
    prompts = X3.spec_prompts(lambda t: known.get(text[t], [1, 2, 3]))
    assert len(prompts) == 280 == len({i for i, _, _ in prompts})
    order = [i for i, _, _ in prompts]
    assert all(order[order.index(f"{n}:1") + 1] == f"{n}:2" for n in mt) and [g for _, g, _ in prompts][:40].count("rag") < 20
    with pytest.raises(AssertionError, match="tokens differ"):
        X3.spec_prompts(lambda t: [1, 2, 3])


def test_session_resumes_with_token_recycling_and_scores(setting, tmp_path, monkeypatch):  # noqa: F811
    q, p, prompts, gold, documents = setting
    for name in ("HOLDOUT", "SPEC"):    # no clock in any decision: runs repeat exactly
        monkeypatch.setattr(M, name, {k: replace(v, stop="") for k, v in getattr(M, name).items()})
    monkeypatch.setattr(S3, "FULL", dict(holdout=6, spec=6))
    spec = [(f"{i//2}:{i%2+1}", "mt" if i < 4 else "rag", t) for i, (_, _, t) in enumerate(prompts)]
    work, docs = dict(holdout=prompts, spec=spec), dict(holdout=documents, spec=documents[:26])

    def go(folder, left):
        return X3.experiment(tmp_path/folder, work, docs, EOS, DEV, q, p, LIMIT, left)
    with torch.inference_mode():
        (tmp_path/"whole").mkdir(), (tmp_path/"cut").mkdir()
        assert go("whole", lambda: 1e9)
        left = iter([1e9] * 11 + [0.] * 99)     # six prompts and a progress line, then four of `spec`
        assert not go("cut", lambda: next(left))
        assert len(list((tmp_path/"cut/spec").glob("*.json"))) == 4
        (tmp_path/"cut/manifest.json").write_text("{}")
        X.pack(tmp_path/"cut", X3.ARCHIVE)
        assert K.find_resume(tmp_path/"cut", 3) == tmp_path/"cut"/X3.ARCHIVE
        X.restore(tmp_path/"new", tmp_path/"cut"/X3.ARCHIVE, (*X3.PHASES, "state"))
        assert go("new", lambda: 1e9)
    (tmp_path/"whole/manifest.json").write_text("{}")
    one, two = (S.load(tmp_path/f, S3.NAMES)[0] for f in ("whole", "new"))
    keep = lambda row: {a: ([r["draft"] for r in x["rounds"]], x.get("calls"), x["tokens"], x["counts"].get("rounds")) for a, x in row["runs"].items()}  # noqa: E731
    for name in S3.NAMES:
        assert len(one[name]) == 6 and [keep(r) for r in one[name]] == [keep(r) for r in two[name]]
        assert all(run["tokens"] == gold[prompts[i][0]] for i, r in enumerate(two[name]) for run in r["runs"].values())
    a, b = (np.load(tmp_path/f/"state/spec.npz") for f in ("whole", "new"))
    assert int(a["count"]) == int(b["count"]) == 6 and np.array_equal(a["values"], b["values"]) and len(a["rows"]) > 3
    moved = [r["weights"]["mimir64_mixfrozen"] for r in two["holdout"]]
    assert np.allclose(moved[0], DEV) and moved[0] == moved[-1]
    result = S3.score(two)
    assert set(result["verdicts"]) == {"P112", "P113", *(f"P{i}" for i in range(127, 132))} and result["verdicts"]["P131"]
    assert set(result["spec"]["ratios"]) == {"all", "mt", "rag"} and "token_recycling" not in result["spec"]["drafter_calls_saved_pct"]["all"]
    assert "Spec-Bench" in S3.markdown(result)
    S.export(two, tmp_path, {None: []})
    assert len((tmp_path/"per_prompt.csv").read_text().splitlines()) == 1 + 6 * 7 + 6 * 6
    partial = S3.score(dict(holdout=two["holdout"], spec=two["spec"][:3]))
    assert set(partial["verdicts"]) == {"P113", "P127", "P128"} and S3.markdown(partial)
    (tmp_path/"bad/state").mkdir(parents=True)
    X.save_recycling(tmp_path/"bad", "spec", 9, np.ones((4, 8), int))
    with pytest.raises(AssertionError, match="another prompt"):
        X.load_recycling(tmp_path/"bad", "spec", 4, np.zeros((4, 8), int))


def test_two_turns_are_one_unit_and_groups_are_read_apart():
    def row(question, turn, group, ms):
        return dict(id=f"{question}:{turn}", dataset=group, outputs={}, drafts={}, order=list(ms), weights={},
                    runs={a: dict(tokens=[1] * 100, counts=dict(wall_ms=v, draft_forwards=0 if a in (S3.TARGET, S3.RECYCLING) else v / 50, rounds=10)) for a, v in ms.items()})
    ms = {S3.TARGET: 6000, S3.RECYCLING: 4000, "fixed32": 2300, "fixed64": 2200, "bucket64_drafts": 2150, "mimir64": 2000}
    slow = dict(ms, mimir64=2300)
    groups = ["mt", "translation", "summarization", "qa", "math_reasoning", "rag"]
    rows = [row(f"{g}{k}", t, g, ms) for g in groups for k in range(40) for t in ((1, 2) if g == "mt" else (1,))]
    units = S3.Units(rows, "spec")
    assert len(rows) == 280 and len(units.units) == 240 and (units.w.sum(1) == 240).all()
    s = S3.score(dict(holdout=[], spec=rows))
    assert s["verdicts"] == dict(P112=True, P129=True, P130=True) and s["spec"]["ratios"]["qa"]["fixed64"] == [1.1, 1.1, 1.1]
    rows = [r if r["dataset"] != "rag" else row(r["id"][:-2], 1, "rag", slow) for r in rows]
    assert S3.score(dict(holdout=[], spec=rows))["verdicts"] == dict(P112=True, P129=True, P130=False)
