"""Extension 1 (docs/MEMORY_E2E_PREDICTIONS.vi.md, P87-P90): the cost rule with frozen cost terms, and the P-free replay
of a whole decode from Q and the output text."""

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src")]

import benchmark_full_eval as E  # noqa: E402
from benchmark_dllm_ar32 import decode_ar  # noqa: E402
import frontier_e2e_core as F  # noqa: E402
import memory_bank as mb  # noqa: E402
from test_generality import llama  # noqa: E402
from test_review2_runs import PROMPTS, corpus_with  # noqa: E402

EOS = {47}


@pytest.fixture(autouse=True)
def tiny_setup(monkeypatch):
    torch.set_num_threads(1)
    monkeypatch.setattr(F, "FAKE_RANGE", (20, 46))
    yield
    F.HANDOFF.clear()
    F.RANKERS.clear()


def test_fixedcost_handoff_never_reads_the_clock():
    h = F.Handoff(mode="fixedcost")
    before = (h.q_ms, h.p_ms, h.rate)
    h.start_round()
    h.add_token((-0.1, 2.0, 0.3))
    h.observe_packet(1e6, 3)                 # absurd timings must not move the cost terms
    h.observe_round(1, 1, 2, 1e6, 1e6)
    assert (h.q_ms, h.p_ms, h.rate) == before and h.ybar != F.COST_PRIOR[2]
    assert h.w != list(F.HAZARD_PRIOR)       # the hazard still learns from P's verdicts
    adaptive = F.Handoff(mode="cost")
    adaptive.observe_packet(1e6, 3)
    assert adaptive.q_ms != F.COST_PRIOR[0]
    restored = F.Handoff().load(h.state())
    assert restored.mode == "fixedcost"


@pytest.mark.parametrize("branches", [False, True])
def test_oracle_verify_matches_the_tree_walk(branches):
    reference = (5, 6, 7, 8, 9, 47)
    draft = (5, 6, 1, 2)
    br = {(5, 6, 7), (5, 6, 7, 8)} if branches else set()
    counts = F.Counter()
    path, accepted = F.oracle_verify(reference, 0, draft, br, EOS, 10, counts)
    if branches:
        assert path == (5, 6, 7, 8, 9) and accepted == 4 and counts["p_tree_calls"] == 1
    else:
        assert path == (5, 6, 7) and accepted == 2
    # EOS inside the tree is accepted and ends the round; the output budget caps the walk.
    assert F.oracle_verify(reference, 3, (8, 9, 47), set(), EOS, 10, counts) == ((8, 9, 47), 3)
    assert F.oracle_verify(reference, 0, (5, 6, 7), set(), EOS, 2, counts) == ((5, 6), 2)


def counts_of(res):
    c = res["counts"]
    return c["draft_forwards"], c["rounds"], c.get("handoff_early", 0), [r["draft"] for r in res["rounds"]]


def test_replay_from_q_and_text_is_exact_for_the_fixed_cost_rule():
    """Real decode (Q + P) then a P-free replay against the real output: same drafts, same Q and P call counts on every
    prompt, also across prompts (the hazard and the memory carry over) and with memory."""
    q, p = llama(7), llama(3)
    for arm in ("fixed2_fcost", "fixed2_fcost+mem_all"):
        F.ARMS.setdefault(arm, F.ARMS[mb.memory_base(arm)[0]])
    real_bank, sim_bank = corpus_with([5, 8, 6, 9] * 4), corpus_with([5, 8, 6, 9] * 4)
    with torch.inference_mode():
        for arm in ("fixed2_fcost", "fixed2_fcost+mem_all"):
            F.HANDOFF.clear()
            real_out = []
            for ids in PROMPTS:
                res = F.run(q, p, list(ids), real_bank, EOS, 32, arm)
                assert res["tokens"] == decode_ar(p, ids, EOS, 32)["token_ids"]
                real_out.append(res)
                if "+mem_all" in arm:
                    E.remember(real_bank, ids, res["tokens"])
            F.HANDOFF.clear()
            for ids, res in zip(PROMPTS, real_out):
                sim = F.run(q, None, list(ids), sim_bank, EOS, 32, arm, oracle=res["tokens"])
                assert sim["tokens"] == res["tokens"]
                assert counts_of(sim) == counts_of(res), arm
                assert "p_tree_calls" not in sim["counts"] or sim["counts"]["p_tree_calls"] == res["counts"]["p_tree_calls"]
                if "+mem_all" in arm:
                    E.remember(sim_bank, ids, sim["tokens"])


def test_m5_suite_is_well_formed():
    E.register_memory_arms()
    arms, pairs = E.SUITES["m5_qwen"]
    assert arms[0] == E.REFERENCE and len(set(arms)) == len(arms) and all(a in arms and b in arms for a, b in pairs)
    assert "m5_qwen" in E.MEMORY_SUITES and "m5_qwen" in E.BALANCED_SUITES and E.PROMPTS_PER_DOMAIN["m5_qwen"] == 100
    assert F.ARMS["fixed2_fcost+mem_all"] is F.ARMS["fixed2_fcost"] and F.ARMS["fixed2_fcost"].stop == "fixedcost"
    assert F.ARMS["fixed2_fcost"].routing == F.ARMS["fixed2_stop"].routing


def test_harness_replay_of_a_session_is_exact_for_the_fixed_cost_arms(tmp_path):
    """End to end through the harness: a tiny m5 session (Q + P), then replay_session from its results ZIP."""
    from retrieval_ouro_report import paired
    E.register_memory_arms()
    q, p = llama(7), llama(3)
    prompts = [dict(id=f"math500:{i}", dataset="math500", prompt_tokens=list(ids)) for i, ids in enumerate(PROMPTS)]
    manifest = dict(revision="r" * 40, suite="m5_qwen", arms=list(E.M5_ARMS), prompts=prompts, max_new=24)

    def make_bank(arm):
        return corpus_with([5, 8, 6, 9] * 4)
    with torch.inference_mode():
        session = tmp_path/"session"
        (session/"rows").mkdir(parents=True)
        infer = E.make_infer(q, p, EOS, 24, E.RunState(), measure=False)
        rows, done = E.evaluate(session, manifest, {a: make_bank(a) for a in E.M5_ARMS}, infer, paired,
                                handoff=F.HANDOFF)
        assert done
        replay = tmp_path/"replay"
        replay.mkdir()
        report = E.replay_session(replay, manifest, session/E.ARCHIVE, list(E.REPLAY_ARMS), make_bank, q, EOS, 24)
    for arm in ("fixed2_fcost", "fixed2_fcost+mem_all"):
        for ref in ("self", "target"):     # tiny FP32 models: every output equals target_ar, so both refs are exact
            per = report["arms"][f"{arm}|{ref}"]
            assert all(r["sim_q"] == r["real_q"] and r["sim_rounds"] == r["real_rounds"] for r in per), (arm, ref)
            # drafts are tuples in memory and lists after the JSON round trip: the check must compare them as lists
            assert all(r["same_drafts"] and r["same_trees"] for r in per), (arm, ref)
    assert (replay/"replay.json").is_file()


def test_pipeline_runs_m5_then_its_replay(tmp_path):
    import json
    from types import SimpleNamespace
    import kaggle_pipeline as K
    assert K.expand("M5") == ["m5", "m5_replay"] and K.EVAL["m5"] == ("m5_qwen", None)
    args = SimpleNamespace(hours=5., started=K.perf_counter(), input="seed.zip", revision="a" * 40, bundles=None)
    with pytest.raises(RuntimeError, match="finished m5"):
        K.command_for("m5_replay", args, tmp_path, None, ROOT/"scripts")
    folder = tmp_path/"replay"
    folder.mkdir()
    assert not K.done("m5_replay", folder)
    (folder/"replay.json").write_text(json.dumps(dict(finished=True)))
    assert K.done("m5_replay", folder)
