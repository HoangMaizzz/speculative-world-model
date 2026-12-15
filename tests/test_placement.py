"""Placement suite (docs/MEMORY_E2E_PREDICTIONS.vi.md, P26-P33): Ouroboros gamma 4/16 against the in-drafter tree,
the memory x stop-rule 2x2, the 64-node width check, and the logs for replaying stop decisions."""

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src")]

import benchmark_full_eval as E  # noqa: E402
from benchmark_dllm_ar32 import decode_ar  # noqa: E402
import frontier_e2e_core as F  # noqa: E402
import kaggle_pipeline as K  # noqa: E402
from ouroboros_reference.cache_engine import CacheEngine  # noqa: E402
from test_generality import llama  # noqa: E402


@pytest.fixture(autouse=True)
def one_thread():
    torch.set_num_threads(1)
    yield
    F.LOG_HAZARD = False
    F.HANDOFF.clear()


def wide_corpus(gold, seed=0, docs=60):
    """The gold output twice plus many random documents over the same small vocabulary, so the retrieval tree has far
    more than 32 candidate continuations at most positions."""
    rng = np.random.default_rng(seed)
    corpus = F.Index()
    corpus.append([], list(gold) * 2)
    for _ in range(docs):
        corpus.append([], rng.integers(0, 47, size=24).tolist())
    return corpus


def test_placement_suite_is_well_formed():
    arms, pairs = E.SUITES["placement"]
    assert arms == E.PLACEMENT_ARMS and arms[0] == E.REFERENCE
    assert all(a in arms and b in arms for a, b in pairs)
    assert "placement" in E.MEMORY_SUITES and "placement" not in E.BUNDLE_SUITES
    assert E.SUITE_CONFIG["placement"] == E.CONFIG and E.PROMPTS_PER_DOMAIN["placement"] == 100
    assert (E.suite_family("placement"), E.suite_workload("placement")) == ("qwen", "math")
    assert F.ARMS["fixed2_stop_w64"].width == 64 and F.ARMS["fixed2_stop"].width == F.WIDTH == 32
    E.register_memory_arms()
    assert F.ARMS["fuse_only+mem_all"] is F.ARMS["fuse_only"]
    assert all(E.settings_name(a) in F.ARMS for a in arms if not a.startswith(("target", "ouro")))
    assert K.expand("P") == ["placement"]
    args = SimpleNamespace(hours=11.0, started=__import__("time").perf_counter(), revision="a" * 40, input="/in",
                           bundles=None)
    cmd = K.command_for("placement", args, Path("/tmp/w"), None, ROOT/"scripts")
    assert cmd[cmd.index("--suite") + 1] == "placement" and "--bundle" not in cmd


def test_width_64_packs_more_nodes_and_stays_lossless():
    q, p = llama(7), llama(3)
    prompts = ([5, 8, 6, 9, 5, 8, 6, 9], [6, 9, 5, 8, 6, 9, 5, 8])
    infer = E.make_infer(q, p, {47}, 32, E.RunState(), measure=False)
    peaks = {}
    with torch.inference_mode():
        for ids in prompts:
            gold = decode_ar(p, ids, {47}, 32)["token_ids"]
            for arm in ("fixed2_stop", "fixed2_stop_w64"):
                F.HANDOFF.clear()
                result = infer(ids, wide_corpus(gold), arm)
                assert result["tokens"] == gold, arm
                peaks[arm] = max(peaks.get(arm, 0), result["counts"]["peak_q_candidate_nodes"])
    assert peaks["fixed2_stop"] <= 32 < peaks["fixed2_stop_w64"] <= 64


def test_ouroboros_16_keeps_its_own_pool_and_is_lossless():
    q, p = llama(7), llama(3)
    state = E.RunState(ouro=CacheEngine(7, 20), ouro16=CacheEngine(7, 20))
    infer = E.make_infer(q, p, {47}, 32, state, measure=False)
    ids = [5, 8, 6, 9, 5, 8, 6, 9]
    with torch.inference_mode():
        gold = decode_ar(p, ids, {47}, 32)["token_ids"]
        result = infer(ids, F.Index(), "ouro16_hist")
    assert result["tokens"] == gold and result["counts"]["draft_forwards"] > 0
    assert state.ouro16.token_map and not state.ouro.token_map
    restored = E.RunState(ouro=CacheEngine(7, 20), ouro16=CacheEngine(7, 20))
    restored.load(state.dump())
    assert restored.ouro16.token_map == state.ouro16.token_map


def test_stop_rounds_log_one_hazard_row_per_drafted_token():
    q, p = llama(7), llama(3)
    infer = E.make_infer(q, p, {47}, 32, E.RunState(), measure=False)
    ids = [5, 8, 6, 9, 5, 8, 6, 9]
    with torch.inference_mode():
        gold = decode_ar(p, ids, {47}, 32)["token_ids"]
        F.LOG_HAZARD = False
        quiet = infer(ids, wide_corpus(gold), "fuse_stop")
        F.HANDOFF.clear()
        F.LOG_HAZARD = True
        logged = infer(ids, wide_corpus(gold), "fuse_stop+mem_all")
        free = infer(ids, wide_corpus(gold), "fuse_only")
    assert all("hazard_x" not in r for r in quiet["rounds"])
    assert logged["tokens"] == gold
    for r in logged["rounds"]:
        assert len(r["hazard_x"]) == len(r["draft"]) and all(len(x) == 3 for x in r["hazard_x"])
    assert all("hazard_x" not in r for r in free["rounds"])     # no stop rule, nothing to replay


def test_q_top8_follows_the_target_output():
    q, p = llama(7), llama(3)
    ids = [5, 8, 6, 9, 5, 8, 6, 9]
    with torch.inference_mode():
        gold = decode_ar(p, ids, {47}, 16)["token_ids"]
        top = E.q_top(q, ids, gold)
        for t in (0, 3, len(gold) - 1):
            expected = q(torch.tensor([ids + gold[:t]])).logits[0, -1].float().log_softmax(-1).topk(8)
            assert top["ids"][t] == expected.indices.tolist()
            assert np.allclose(top["logprobs"][t], expected.values.tolist(), atol=2e-3)
    assert len(top["ids"]) == len(top["logprobs"]) == len(gold) and all(len(r) == 8 for r in top["ids"])
    assert E.q_top(q, ids, []) == dict(ids=[], logprobs=[])


def test_evaluate_stores_the_annotation_and_resumes():
    prompts = [dict(id=f"{'math500' if i % 2 == 0 else 'gsm8k'}:{i}", dataset="math500" if i % 2 == 0 else "gsm8k",
                    prompt_tokens=[i + 1, 3]) for i in range(4)]
    manifest = dict(revision="r" * 40, suite="placement", arms=list(E.PLACEMENT_ARMS), prompts=prompts, max_new=8)

    def infer(prompt, bank, arm, limit=8):
        return dict(tokens=[prompt[0], 2], counts=dict(wall_ms=10. if arm == "target_ar" else 5.), rounds=[])

    from retrieval_ouro_report import paired
    seen = []

    def annotate(prompt, runs):
        seen.append(prompt[0])
        return dict(q_top8=dict(ids=[[prompt[0]]], logprobs=[[0.]]))

    with TemporaryDirectory() as tmp:
        out = Path(tmp)
        (out/"rows").mkdir()
        rows, done = E.evaluate(out, manifest, {a: F.Index() for a in manifest["arms"]}, infer, paired,
                                annotate=annotate)
        assert done and seen == [1, 2, 3, 4]
        assert [r["annotation"]["q_top8"]["ids"][0][0] for r in rows] == [1, 2, 3, 4]
        rows, done = E.evaluate(out, manifest, {a: F.Index() for a in manifest["arms"]}, infer, paired,
                                annotate=annotate)
        assert done and seen == [1, 2, 3, 4] and rows[2]["annotation"]["q_top8"]["ids"] == [[3]]


def test_report_judges_the_placement_suite():
    import memory_e2e_report as R
    walls = dict(target_ar=(625, 0, 10, 0), ouro4_hist=(352, 4, 2, 52), ouro16_hist=(360, 6, 1, 52),
                 fuse_only=(284, 5, 1, 36), **{"fuse_only+mem_all": (262, 4.4, 1, 36.5)}, fuse_stop=(246, 4, 1.1, 37),
                 **{"fuse_stop+mem_all": (228, 3.5, 1.08, 37.5)}, fixed2_stop=(233, 3.8, 1.04, 36.3),
                 fixed2_stop_w64=(232, 3.6, 1.03, 37.8))
    rows = []
    for i in range(20):
        d = ("math500", "gsm8k")[i % 2]
        runs = {}
        for arm, (wall, q, p, ms) in walls.items():
            runs[arm] = dict(tokens=[1] * 10, counts=dict(wall_ms=wall + (i % 3), draft_forwards=q * 10,
                                                          rounds=p * 10, draft_ms=q * 10 * ms, verify_ms=p * 600))
        rows.append(dict(dataset=d, prompt=f"{d}:{i}", runs=runs, exact={a: True for a in runs}))
    stats = {a: R.arm_stats(rows, a) for a in walls}
    checks = R.predictions_placement(rows, stats)
    assert [c["id"] for c in checks] == [f"P{i}" for i in range(26, 34)]
    assert all(isinstance(c["held"], bool) for c in checks)
    assert {c["id"] for c in checks if c["held"]} >= {"P26", "P28", "P29"}
    json.dumps(checks)
