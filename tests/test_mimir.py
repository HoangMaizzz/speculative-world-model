"""MimirDraft session 1: the C++ engine against the Python production policies, lossless output, resume, scoring."""
from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src")]

from benchmark_dllm_ar32 import decode_ar  # noqa: E402
import frontier_e2e_core as F  # noqa: E402
import mimir_engine as M  # noqa: E402
import mimir_score as S  # noqa: E402
import mimir_session as X  # noqa: E402
from test_generality import llama  # noqa: E402

EOS, LIMIT, DEV = {47}, 48, [.01 * i for i in range(168)]


@pytest.fixture(autouse=True)
def one_thread():
    torch.set_num_threads(1)
    yield
    F.HANDOFF.clear()
    F.RANKERS.clear()


@pytest.fixture(scope="module")
def setting():
    q, p = llama(7), llama(3)
    rng = np.random.default_rng(0)
    prompts = [("a:%d" % i, "ab"[i % 2], rng.integers(0, 47, size=12).tolist() * 2) for i in range(6)]
    with torch.inference_mode():
        gold = {i: decode_ar(p, t, EOS, LIMIT)["token_ids"] for i, _, t in prompts}
        drafts = [decode_ar(q, t, EOS, LIMIT)["token_ids"] for _, _, t in prompts]     # texts in Q's own language, so trees hit
    documents = [rng.integers(0, 47, size=30).tolist() for _ in range(20)] + drafts + list(gold.values())
    return q, p, prompts, gold, documents


def engine(cfg, documents):
    return M.Engine(cfg, EOS, 48, documents, DEV)


@pytest.mark.parametrize("arm,cfg", [
    ("fuse_only", M.Config(routing="fuse", stop="")), ("fixed2", M.Config(stop="")), ("w64", M.Config(width=64, stop="")),
    ("rank", M.Config("bucket", stop=""))])
def test_engine_repeats_the_python_policies(arm, cfg, setting, monkeypatch):
    q, p, prompts, gold, documents = setting
    monkeypatch.setitem(F.ARMS, "w64", F.Arm(routing="fixed2", width=64))
    monkeypatch.setitem(F.ARMS, "rank", F.Arm(routing="fixed2", rank="bucket"))
    bank, e, hits = F.Index(), engine(cfg, documents), 0
    for d in documents:
        bank.append([], d)
    with torch.inference_mode():
        for pid, _, prompt in prompts:
            old, new = F.run(q, p, prompt, bank, EOS, LIMIT, arm), M.run(q, p, prompt, e, EOS, LIMIT)
            bank.append([], old["tokens"])
            assert old["tokens"] == new["tokens"] == gold[pid]
            for a, b in zip(old["rounds"], new["rounds"], strict=True):
                assert (tuple(a["draft"]), a["q_packets"], tuple(a["emitted"])) == (tuple(b["draft"]), b["q_packets"], tuple(b["emitted"]))
            assert old["counts"]["tree_nodes"] == new["counts"]["tree_nodes"]
            hits += old["counts"]["q_used_nodes"]
    assert hits > 50


def test_every_arm_is_lossless_and_bounded(setting):
    q, p, prompts, gold, documents = setting
    drafts = {}
    with torch.inference_mode():
        for name, cfg in {**M.SPEED, **M.NOISE}.items():
            e, state = engine(cfg, documents), F.Handoff(mode=cfg.stop) if cfg.stop else None
            for pid, _, prompt in prompts[:3]:
                out = M.run(q, p, prompt, e, EOS, LIMIT, state)
                assert out["tokens"] == gold[pid], name
                assert max(c[1] for c in out["calls"]) <= cfg.width and sum(c[0] for c in out["calls"]) == sum(len(r["draft"]) for r in out["rounds"])
                assert len(out["calls"]) == out["counts"]["draft_forwards"] == sum(r["q_packets"] for r in out["rounds"])
                if not cfg.stop:        # a tree never changes what the drafter writes
                    assert drafts.setdefault(pid, [r["draft"] for r in out["rounds"]]) == [r["draft"] for r in out["rounds"]], name
            moved = cfg.kind == "mimir" and e.weights() != engine(cfg, documents[:1]).weights()
            assert moved == (cfg.kind == "mimir" and cfg.lr > 0), name


def test_dev_weights_are_loaded_and_fit_four_sources(setting):
    weights = json.loads((ROOT/"configs/mimir_dev_weights.json").read_text())["weights"]
    cfg = M.SPEED["mimir64_devfrozen"]
    assert np.allclose(M.Engine(cfg, EOS, 48, [], weights).weights(), weights)
    assert M.Engine(replace(cfg, dev_weights=False), EOS, 48, [], weights).weights()[0] == pytest.approx(.15)


def test_session_resumes_to_the_same_state_and_scores(setting, tmp_path, monkeypatch):
    q, p, prompts, gold, documents = setting
    monkeypatch.setattr(M, "SPEED", {k: replace(v, stop="") for k, v in M.SPEED.items()})     # no clock in any decision: runs repeat exactly
    documents = documents[:26]
    with torch.inference_mode():
        assert X.experiment(tmp_path/"whole", prompts, documents, EOS, DEV, q, p, LIMIT, lambda: 1e9)
        for stop in (3, 5):             # the budget ends inside the first and then inside the second phase
            left = iter([1e9] * stop + [0.] * 99)
            assert not X.experiment(tmp_path/"cut", prompts, documents, EOS, DEV, q, p, LIMIT, lambda: next(left))
        assert X.experiment(tmp_path/"cut", prompts, documents, EOS, DEV, q, p, LIMIT, lambda: 1e9)
    X.pack(tmp_path/"cut")
    copy = tmp_path/"copy"
    copy.mkdir()
    (tmp_path/"cut/manifest.json").write_text("{}")
    X.pack(tmp_path/"cut")
    X.restore(copy, tmp_path/"cut"/X.ARCHIVE)
    assert len(list(copy.rglob("*.json"))) == 13
    keep = lambda row: {a: ([r["draft"] for r in x["rounds"]], x.get("calls"), x["tokens"]) for a, x in row["runs"].items()}  # noqa: E731
    (tmp_path/"whole/manifest.json").write_text("{}")
    (one, _), (two, _) = S.load(tmp_path/"whole"), S.load(tmp_path/"cut"/X.ARCHIVE)
    for name in ("speed", "noise"):
        assert [r["weights"] for r in one[name]] == [r["weights"] for r in two[name]] and [keep(r) for r in one[name]] == [keep(r) for r in two[name]]
    s = S.score(two)
    assert s["prompts"] == dict(speed=6, noise=6) and set(s["verdicts"]) == {"P106", "P107", "P108", "P109", "P110", "P115", "P116"} and s["verdicts"]["P110"]
    assert s["noise"]["same_drafts_in_all_arms"] == 6 and s["speed"]["table"]["mimir64"]["same_output_as_target"] == 6
    assert "P106" in S.markdown(s)
    S.export(two, tmp_path)
    calls = [json.loads(x) for x in (tmp_path/"calls.jsonl").read_text().splitlines()]
    assert len(calls) == sum(r["runs"][a]["counts"]["draft_forwards"] for rows in two.values() for r in rows for a in r["runs"] if a.startswith("mimir"))
    assert len((tmp_path/"per_prompt.csv").read_text().splitlines()) == 1 + 6 * 10 + 6 * 8
    assert S.score(dict(speed=two["speed"][:4], noise=[]))["verdicts"].keys() == {"P106", "P107", "P108", "P115", "P116"}


def test_check_catches_a_wrong_token_and_frozen_weights():
    cfg = {"mimir64": M.SPEED["mimir64"]}
    row = dict(id="x", runs=dict(mimir64=dict(calls=[[1, 64, .5, 0, []]])), outputs={}, drafts={}, weights=dict(mimir64=[1.]))
    X.check("t", [row], cfg, dict(mimir64=[0.]))
    with pytest.raises(RuntimeError, match="did not move"):
        X.check("t", [row], cfg, dict(mimir64=[1.]))
    with pytest.raises(RuntimeError, match="logit gap"):
        X.check("t", [dict(row, outputs=dict(mimir64=dict(reference_minus_other=.5)))], cfg, dict(mimir64=[0.]))


def test_workload_is_complete():
    prompts, documents, eos, models, weights = X.workload()
    assert len({i for i, _, _ in prompts}) == 200 and len(documents) == 3016 and len(weights) == 168 and len(models) == 2
    assert {d for _, d, _ in prompts} == {"math500", "gsm8k"}
