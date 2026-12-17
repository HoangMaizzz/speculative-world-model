"""Round 3 (docs/MEMORY_E2E_PREDICTIONS.vi.md, P58-P64): self-calibrating tree ranking, memory sources left out one
at a time, the one-session main tables and their two pipeline groups."""

from dataclasses import replace
import json
from pathlib import Path
import pickle
import sys
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src")]

import benchmark_full_eval as E  # noqa: E402
from benchmark_dllm_ar32 import decode_ar  # noqa: E402
import frontier_e2e_core as F  # noqa: E402
import kaggle_pipeline as K  # noqa: E402
import memory_bank as mb  # noqa: E402
import rank_calibration as R  # noqa: E402
from retrieval_tree_policy import ARMS as TREE_ARMS, edge_weights  # noqa: E402
from test_generality import llama  # noqa: E402
from test_review2_runs import PROMPTS, corpus_with  # noqa: E402


@pytest.fixture(autouse=True)
def tiny_setup(monkeypatch):
    torch.set_num_threads(1)
    monkeypatch.setattr(F, "FAKE_RANGE", (20, 46))
    monkeypatch.setitem(F.ARMS, "fuse_rank", F.Arm(routing="fuse", rank="bucket"))
    yield
    F.HANDOFF.clear()
    F.RANKERS.clear()


def test_round3_suites_are_well_formed():
    E.register_memory_arms()
    for suite in E.ROUND3_SUITES:
        arms, pairs = E.SUITES[suite]
        assert len(set(arms)) == len(arms) and all(a in arms and b in arms for a, b in pairs)
        assert suite in E.MEMORY_SUITES and suite in E.BALANCED_SUITES and E.PROMPTS_PER_DOMAIN[suite] == 100
        for arm in arms:
            assert arm in ("target_ar", *E.P_ONLY, *E.OURO) or E.settings_name(arm) in F.ARMS, arm
            if "+" in arm and arm not in E.OURO:
                assert F.ARMS[arm] is F.ARMS[mb.memory_base(arm)[0]], arm
    for suite in E.TABLE_SUITES:
        arms = E.SUITES[suite][0]
        assert arms[0] == E.REFERENCE and {"fixed2_stop+mem_all", "fixed2_rank+mem_all"} <= set(arms)
    assert "ouro4_hist" not in E.TABLE_LLAMA_ARMS and "rest" not in E.TABLE_CODE_ARMS
    assert {"table_llama", "table_code"} <= set(E.BUNDLE_SUITES) and "table_qwen" not in E.BUNDLE_SUITES
    assert E.suite_family("table_llama") == "llama" and E.suite_workload("table_code") == "code"
    assert E.SUITES["loo_qwen"][0][0] == "fixed2_stop+mem_all" and "loo_qwen" not in E.BUNDLE_SUITES
    assert F.ARMS["fixed2_noH"].drop == "H" and F.ARMS["fixed2_noR"].drop == "R"
    assert F.ARMS["fixed2_rank"].rank == "bucket" and F.ARMS["fixed2_rank"].stop == "cost"


def random_index(seed, docs=30, vocab=40):
    rng = np.random.default_rng(seed)
    index = F.Index()
    for _ in range(docs):
        index.append([], rng.integers(0, vocab, size=20).tolist())
    return index


@pytest.mark.parametrize("seed", range(6))
def test_node_candidates_match_production_edge_weights(seed):
    settings = TREE_ARMS["w32_backoff"]
    rng = np.random.default_rng(100 + seed)
    sources = [(random_index(seed), 1.), (random_index(seed + 50), .75), (random_index(seed + 90, docs=3), 1.5)]
    if seed % 2:
        sources = [(F.FakeCompetitors(idx, 3, 1.), w) for idx, w in sources]
    for _ in range(40):
        key = tuple(rng.integers(0, 40, size=4).tolist())
        for top_k in (6, 2):
            want = edge_weights(key, sources, settings)
            total = want.total()
            got = R.node_candidates(key, sources, settings, top_k)
            assert [t for t, _, _ in got] == [t for t, _ in want.most_common(top_k)]
            assert all(abs(s - w / total) < 1e-12 for (_, s, _), (_, w) in zip(got, want.most_common(top_k)))
            assert all(f[0] == r for r, (_, _, f) in enumerate(got))


def test_calibrator_starts_at_the_share_and_learns():
    c = R.BucketCalibrator()
    f = (0, 3, 2, 4, 3)
    assert c.score(.4, f, 1) == .4
    for _ in range(200):
        c.update(f, 1, 1)
    assert c.score(.4, f, 1) > .9 and c.labels == 200
    g = (1, 3, 1, 2, 2)
    for _ in range(200):
        c.update(g, 1, 0)
    assert c.score(.4, g, 1) < .1
    # Unseen fine cell: falls back to the coarser cells it shares.
    assert c.score(.4, (0, 3, 0, 0, 0), 1) > .4
    restored = R.BucketCalibrator().load(pickle.loads(pickle.dumps(c.state())))
    for cell in (f, g, (0, 3, 0, 0, 0)):
        assert restored.score(.4, cell, 1) == c.score(.4, cell, 1)


def test_rank_and_leave_one_out_arms_are_lossless():
    q, p = llama(7), llama(3)
    infer = E.make_infer(q, p, {47}, 32, E.RunState(), measure=False)
    with torch.inference_mode():
        for ids in PROMPTS:
            gold = decode_ar(p, ids, {47}, 32)["token_ids"]
            results = {}
            for arm in ("fuse_only+mem_all", "fuse_rank+mem_all", "fixed2_rank+mem_all", "fixed2_noH+mem_all",
                        "fixed2_noR+mem_all", "fixed2_stop+mem_frozen"):
                F.ARMS.setdefault(arm, F.ARMS[mb.memory_base(arm)[0]])
                E.register_memory_arms()
                results[arm] = infer(ids, corpus_with(gold), arm)
                assert results[arm]["tokens"] == gold, arm
            drafts = lambda r: [x["draft"] for x in r["rounds"]]  # noqa: E731
            # Ranking only changes which paths Q checks, never Q's greedy drafts.
            assert drafts(results["fuse_rank+mem_all"]) == drafts(results["fuse_only+mem_all"])
            assert results["fuse_rank+mem_all"]["counts"]["rank_learn_ms"] >= 0
    assert F.RANKERS["fuse_rank+mem_all"].labels > 0 and F.RANKERS["fixed2_rank+mem_all"].labels > 0


def test_no_history_source_gives_q_less_to_check():
    q, p = llama(7), llama(3)
    infer = E.make_infer(q, p, {47}, 24, E.RunState(), measure=False)
    ids = [5, 8, 6, 9, 5, 8, 6, 9, 5, 8, 6, 9]
    with torch.inference_mode():
        F.ARMS["fixed2_noH+mem_all"] = F.ARMS["fixed2_noH"]
        F.ARMS["fixed2_stop+mem_all"] = F.ARMS["fixed2_stop"]
        without = infer(ids, F.Index(), "fixed2_noH+mem_all")
        full = infer(ids, F.Index(), "fixed2_stop+mem_all")
    assert without["tokens"] == full["tokens"]
    assert without["counts"]["tree_nodes"] == 0 < full["counts"]["tree_nodes"]


def test_rankers_survive_a_resume_through_the_run_state():
    F.RANKERS["fixed2_rank+mem_all"] = R.BucketCalibrator()
    F.RANKERS["fixed2_rank+mem_all"].update((0, 1, 1, 1, 1), 0, 1)
    state = E.RunState(rankers=F.RANKERS)
    saved = pickle.loads(pickle.dumps(state.dump()))
    F.RANKERS.clear()
    E.RunState(rankers=F.RANKERS).load(saved)
    assert F.RANKERS["fixed2_rank+mem_all"].labels == 1
    assert "rankers" not in E.RunState().dump()


def test_round3_pipeline_groups_and_commands(tmp_path):
    assert K.expand("M1") == ["table_qwen", "loo_qwen"] and K.expand("M2") == ["table_code", "table_llama"]
    assert "table_llama" in K.GATED and "table_code" not in K.GATED and "table_qwen" not in K.GATED
    assert set(K.GROUPS["M1"] + K.GROUPS["M2"]) <= set(K.INDEPENDENT)
    args = SimpleNamespace(hours=11.0, started=__import__("time").perf_counter(), revision="a" * 40, input="/in",
                           bundles=None)
    cmd = K.command_for("table_qwen", args, tmp_path, None, ROOT/"scripts")
    assert cmd[cmd.index("--suite") + 1] == "table_qwen" and "--bundle" not in cmd
    cmd = K.command_for("loo_qwen", args, tmp_path, None, ROOT/"scripts")
    assert cmd[cmd.index("--suite") + 1] == "loo_qwen" and cmd[cmd.index("--max-new") + 1] == "256"
    with pytest.raises(RuntimeError):
        K.command_for("table_code", args, tmp_path, None, ROOT/"scripts")
    bundles = tmp_path/"bundles"
    bundles.mkdir()
    for family, workload in (("qwen", "code"), ("llama", "math")):
        with ZipFile(bundles/f"{family}_{workload}.zip", "w") as z:
            z.writestr("manifest.json", json.dumps(dict(protocol="memory-bundle-v2", family=family, workload=workload,
                                                        finished=True)))
            z.writestr("outputs.jsonl", f'{{"f": "{family}"}}\n')
    args.bundles = bundles
    for stage, name in (("table_code", "qwen_code.zip"), ("table_llama", "llama_math.zip")):
        cmd = K.command_for(stage, args, tmp_path, None, ROOT/"scripts")
        assert cmd[cmd.index("--bundle") + 1].endswith(name)


def test_followup_suites_and_groups(tmp_path):
    E.register_memory_arms()
    for suite in E.FOLLOWUP_SUITES:
        arms, pairs = E.SUITES[suite]
        assert len(set(arms)) == len(arms) and all(a in arms and b in arms for a, b in pairs)
        assert suite in E.MEMORY_SUITES and suite in E.BALANCED_SUITES
        for arm in arms:
            assert arm == "target_ar" or E.settings_name(arm) in F.ARMS, arm
    assert E.PROMPTS_PER_DOMAIN["eos_qwen"] == 50 and E.PROMPTS_PER_DOMAIN["order_s2"] == 100
    assert len(set(E.ORDER_SEEDS.values())) == 3 and "grid_llama" in E.BUNDLE_SUITES
    assert F.ARMS["fuse_fake0"].fake == (3, 0.) and F.ARMS["fuse_fakeh"].fake == (3, .5)
    assert K.expand("M3") == ["decoy", "order1", "order2", "order3", "eos"] and K.expand("M4") == ["llama_grid"]
    assert "llama_grid" in K.GATED and set(K.GROUPS["M3"] + K.GROUPS["M4"]) <= set(K.INDEPENDENT)
    args = SimpleNamespace(hours=11.0, started=__import__("time").perf_counter(), revision="a" * 40, input="/in",
                           bundles=None)
    cmd = K.command_for("eos", args, tmp_path, None, ROOT/"scripts")
    assert cmd[cmd.index("--max-new") + 1] == "1024" and cmd[cmd.index("--suite") + 1] == "eos_qwen"
    cmd = K.command_for("order3", args, tmp_path, None, ROOT/"scripts")
    assert cmd[cmd.index("--suite") + 1] == "order_s3"


def test_zero_weight_decoys_leave_the_tree_and_drafts_unchanged():
    q, p = llama(7), llama(3)
    infer = E.make_infer(q, p, {47}, 32, E.RunState(), measure=False)
    with torch.inference_mode():
        for ids in PROMPTS:
            gold = decode_ar(p, ids, {47}, 32)["token_ids"]
            E.register_memory_arms()
            clean = infer(ids, corpus_with(gold), "fuse_only+mem_all")
            zero = infer(ids, corpus_with(gold), "fuse_fake0+mem_all")
            half = infer(ids, corpus_with(gold), "fuse_fakeh+mem_all")
            assert clean["tokens"] == zero["tokens"] == half["tokens"] == gold
            assert [r["draft"] for r in zero["rounds"]] == [r["draft"] for r in clean["rounds"]]
            for key in ("draft_forwards", "tree_nodes"):
                assert zero["counts"][key] == clean["counts"][key], key


def test_suites_without_target_ar_evaluate(tmp_path):
    """loo_qwen, decoy_qwen, order_s*, grid_llama run no target_ar: the first arm is the reference (Kaggle crash 17/12)."""
    import benchmark_full_eval as E
    for suite in ("loo_qwen", "decoy_qwen", "order_s1", "grid_llama"):
        arms = list(E.SUITES[suite][0])
        assert "target_ar" not in arms and E.reference_arm(arms) == arms[0]
        out = tmp_path/suite
        (out/"rows").mkdir(parents=True)
        prompts = [dict(id=f"gsm8k:{i}", dataset="gsm8k", prompt_tokens=[1, 2, 10 + i]) for i in range(3)]
        manifest = dict(arms=arms, prompts=prompts, max_new=8, suite=suite, reference="target_ar")

        def infer(prompt, bank, arm):
            tokens = [4, 5] if arm != arms[-1] else [4, 6]
            return dict(tokens=tokens, counts=dict(wall_ms=10.0, draft_forwards=1, rounds=1, draft_ms=1.0), rounds=[])

        rows, finished = E.evaluate(out, manifest, {a: F.Index() for a in arms}, infer,
                                    lambda *a, **k: {})
        assert finished and len(rows) == 3
        assert all(r["exact"][arms[0]] and not r["exact"][arms[-1]] for r in rows)
        with ZipFile(out/E.ARCHIVE) as z:
            summary = json.loads(z.read("summary.json"))
            assert "per_prompt.csv" in z.namelist()
        comparisons = summary["groups"]["all"]["comparisons"]
        assert all(f"{a}_vs_{arms[0]}" in comparisons for a in arms[1:])
