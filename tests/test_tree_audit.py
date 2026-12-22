"""Audit of the tree decoder (mask, positions, rollback, EOS, hedge lanes, KV): randomised tiny models, prompts, output
budgets and memory contents; every arm must give the target's greedy output token for token, and the P-free replay must
give back the same rounds. The decoder's own asserts check the KV lengths of Q and P after every round."""

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src")]

from benchmark_dllm_ar32 import decode_ar  # noqa: E402
import frontier_e2e_core as F  # noqa: E402
from test_generality import llama  # noqa: E402

ARMS = ("fixed2_stop", "fixed2_fcost", "fuse_only", "fuse_stop", "chain_store", "roots_stop")


@pytest.fixture(autouse=True)
def tiny_setup(monkeypatch):
    torch.set_num_threads(1)
    monkeypatch.setattr(F, "FAKE_RANGE", (20, 46))
    yield
    F.HANDOFF.clear()
    F.RANKERS.clear()


def bank_for(rng, gold, eos_heavy):
    """Memory that sometimes holds the answer, sometimes near-misses of it, sometimes EOS-rich noise."""
    index = F.Index()
    if rng.random() < .7:
        index.append([], list(gold) * 2)
    for _ in range(rng.integers(5, 30)):
        doc = rng.integers(0, 47, size=rng.integers(4, 30)).tolist()
        if eos_heavy and rng.random() < .3:
            doc[rng.integers(len(doc))] = 47
        if len(gold) > 3 and rng.random() < .3:      # near miss: the answer with one token changed
            doc = list(gold)
            doc[rng.integers(len(doc))] = int(rng.integers(0, 47))
        index.append([], doc)
    return index


@pytest.mark.parametrize("seed", range(8))
def test_every_tree_arm_is_lossless_and_replayable(seed):
    rng = np.random.default_rng(1000 + seed)
    q, p = llama(seed + 10), llama(seed + 40, eos=47)
    with torch.inference_mode():
        for trial in range(3):
            prompt = rng.integers(0, 47, size=rng.integers(3, 14)).tolist()
            limit = int(rng.choice([1, 2, 5, 17, 40]))
            gold = decode_ar(p, prompt, {47}, limit)["token_ids"]
            for arm in ARMS:
                F.HANDOFF.clear()
                bank = bank_for(np.random.default_rng(seed * 100 + trial), gold, eos_heavy=trial == 2)
                res = F.run(q, p, list(prompt), bank, {47}, limit, arm)
                assert res["tokens"] == gold, (seed, trial, arm, limit)
                assert len(res["tokens"]) <= limit and (47 not in res["tokens"][:-1])
                assert sum(len(r["emitted"]) for r in res["rounds"]) == len(gold)
                assert all(r["accepted"] <= len(r["emitted"]) for r in res["rounds"])
                if arm == "fixed2_fcost":            # timing-free arm: the replay from the text is exact
                    F.HANDOFF.clear()
                    bank = bank_for(np.random.default_rng(seed * 100 + trial), gold, eos_heavy=trial == 2)
                    sim = F.run(q, None, list(prompt), bank, {47}, limit, arm, oracle=gold)
                    assert [(r["draft"], r["emitted"], r["accepted"]) for r in sim["rounds"]] == \
                           [(r["draft"], r["emitted"], r["accepted"]) for r in res["rounds"]]
