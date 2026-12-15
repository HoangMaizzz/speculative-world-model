"""Regression checks for replay. Set PAPER_RUNS to the local archive directory."""

from collections import Counter
import json
import os
from pathlib import Path

import pytest

from suffix_lab.decoding.tree_policy import ARMS, TreePolicy
from suffix_lab.evaluation.suites import load_suites
from suffix_lab.memory.bank import ClusterBank, load_bundle
from suffix_lab.memory.index import Index
from suffix_lab.replay import memory

ROOT = Path(__file__).resolve().parents[2]


def test_w32_backoff_golden_order_and_packet_count():
    bank = Index()
    bank.append((), (1, 2, 3, 4, 5, 6, 7, 8))
    bank.append((), (1, 2, 3, 4, 9, 10, 11, 12))
    policy = TreePolicy(ARMS["w32_backoff"])
    sources = [(bank, 0.75)]
    paths = policy.build((1, 2, 3, 4), sources, 3, 3, Counter())
    assert paths == [(5,), (9,), (5, 6), (9, 10), (5, 6, 7), (9, 10, 11)]
    assert memory.packets((1, 2, 3, 4), (9, 10, 11, 12), 4, sources, {99}, policy) == 1
    assert memory.packets((1, 2, 3, 4), (9, 99), 4, sources, {99}, policy) == 1


def test_suite_arms_match_the_paper_contract():
    specs = load_suites(ROOT / "configs/suites")
    assert len(specs) == 12 and len(specs["main"].arms) == 15
    assert specs["main"].gpu0_layers == 18
    assert specs["drafter"].prompts_per_domain == 50 and len(specs["drafter"].arms) == 21
    assert specs["cluster_llama"].family == "llama" and specs["cluster_llama"].requires_bundle
    assert specs["cluster_code"].workload == "code"


@pytest.fixture(scope="module")
def paper_runs():
    directory = os.environ.get("PAPER_RUNS")
    if directory is None:
        pytest.skip("Set PAPER_RUNS to run exact regressions on the original local archives")
    return Path(directory)


@pytest.mark.parametrize("arm,expected", [("fuse_only", 25819), ("fuse_stop", 19870)])
def test_main_replays_each_packet(paper_runs, arm, expected):
    manifest, rows = memory.load_run(paper_runs / "main_200_run_a_results.zip", arm)
    seeds = memory.seed_documents(paper_runs / "output/retrieval_alignment_kaggle_input.zip")
    assert len(rows) == 200
    assert memory.replay(manifest, rows, seeds, validate_rounds=True) == expected


def test_llama_cluster_membership(paper_runs):
    _, data, corpus, _ = load_bundle(paper_runs / "memory_corpus_llama.zip")
    seeds = [item["token_ids"] for item in data["corpus"]]
    bank = ClusterBank(Index, seeds, corpus, k=2)
    expected = json.loads(
        (ROOT / "experiments/replay_2026_12_14/cluster_bank_llama.json").read_text(encoding="utf-8")
    )["describe2"]
    assert bank.describe(corpus) == expected


def test_related_memory_replay_uses_published_approximation(paper_runs):
    manifest, rows = memory.load_run(paper_runs / "full_eval_results_diff.zip", "fixed2_stop")
    seeds = memory.seed_documents(paper_runs / "output/retrieval_alignment_kaggle_input.zip")
    assert memory.logged_packets(rows) == 18411
    assert memory.replay(manifest, rows, seeds) == 18346
