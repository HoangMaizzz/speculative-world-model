"""E3 (docs/MEMORY_E2E_PREDICTIONS.vi.md, P100-P105): the same source inside Q, offered to P, or both."""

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
import e3_core as C  # noqa: E402
import e3_placement as R  # noqa: E402
import e3_score as S  # noqa: E402
import frontier_e2e_core as F  # noqa: E402
from test_generality import llama  # noqa: E402
from test_review2_runs import PROMPTS  # noqa: E402

EOS = {47}


@pytest.fixture(autouse=True)
def tiny():
    torch.set_num_threads(1)
    yield
    F.HANDOFF.clear()


def world(golds, seed=0):
    rng = np.random.default_rng(seed)
    noise = [rng.integers(0, 47, size=24).tolist() for _ in range(30)]
    return R.stores(noise[:8], [*golds, *noise[8:]])


def test_copy_index_returns_the_longest_then_latest_match():
    index = C.CopyIndex()
    index.extend([1, 2, 3, 4, 9, 9], new=True)
    index.extend([7, 2, 3, 4, 5, 6], new=True)
    assert index.find((1, 2, 3, 4)) == (4, (9, 9))          # longer match wins over the later one
    assert index.find((8, 2, 3, 4)) == (3, (5, 6))          # same length: the later one; stops at the document end
    assert index.find((3, 4, 5, 6)) is None                 # nothing follows it
    index.extend([5, 5])                                    # same stream goes on
    assert index.find((4, 5, 6)) == (3, (5, 5))
    assert index.find((9, 9, 7)) is None                    # no match across documents


def test_side_nodes_are_a_tree_off_the_main_draft_and_follow_the_hazard():
    index = F.Index()
    index.append((), [1, 2, 3, 4, 1, 2, 5, 6, 7, 1, 2, 5, 6, 8])
    nodes = C.side_nodes((9, 1), (2, 3, 4), [.01, .9, .5], [(index, 1.)], 6, EOS, 10)
    assert len(nodes) <= 6 and all(n[:-1] in nodes or n[:-1] == (2, 3, 4)[:len(n)-1] for n in nodes)
    assert all(n != (2, 3, 4)[:len(n)] for n in nodes)
    assert (2, 5) in nodes and (2, 5, 6) in nodes           # position 1 is where the draft is likely to fail
    assert C.side_nodes((9, 1), (2, 3), [.5, .5], [(index, 1.)], 0, EOS, 10) == set()
    assert all(len(n) <= 2 for n in C.side_nodes((9, 1), (2, 3), [.5, .5], [(index, 1.)], 8, EOS, 2))
    assert all(n[0] != 47 for n in C.side_nodes((9, 1), (47,), [.5], [(index, 1.)], 8, EOS, 9))         # nothing after EOS


@pytest.mark.parametrize("tested", ["store", "prompt"])
def test_every_arm_is_lossless_and_only_the_tested_switch_moves(tested):
    skipped = forced = wins = 0
    with torch.inference_mode():
        for seed in (3, 4, 5):
            q, p = llama(seed + 4), llama(seed)
            if seed == 5:
                q = p                                       # a drafter that always agrees: long accepted drafts
            golds = [decode_ar(p, ids, EOS, 40)["token_ids"] for ids in PROMPTS]
            banks, copies = world([*map(list, PROMPTS), *golds])
            stores = banks if tested == "store" else {True: banks[True], False: banks[True]}
            configs = dict(C.ARMS, always=replace(C.ARMS["S11"], kappa=0.), wide=replace(C.ARMS["11"], nodes=16),
                           none=replace(C.ARMS["11"], nodes=0))
            states = {a: C.ArmState() for a in configs}
            for ids, gold in zip(PROMPTS, golds):
                for arm, cfg in configs.items():
                    res = C.run(q, p, ids, stores, copies, EOS, 40, cfg, tested, states[arm])
                    assert res["tokens"] == gold, (seed, arm)
                    c = res["counts"]
                    assert sum(len(r["emitted"]) for r in res["rounds"]) == len(gold)
                    assert all(len(r["branches"]) <= cfg.nodes for r in res["rounds"])
                    assert all((r["q_packets"] == 0) == r["skipped"] for r in res["rounds"])
                    if not cfg.skip:
                        assert not c["skipped_rounds"]
                    skipped += c["skipped_rounds"] if arm in ("S01", "S11") else 0
                    forced += c["skipped_rounds"] if arm == "always" else 0
                    wins += c["p_branch_wins"]
    assert forced and wins                                  # the new paths were really exercised


def test_q_switch_changes_packets_but_not_a_fixed_draft(monkeypatch):
    """With the stop rule held open and no side nodes, 00 and 10 send P the same drafts; only the Q packets differ."""
    monkeypatch.setattr(F.Handoff, "keep_drafting", lambda self: True)
    q, p = llama(7), llama(3)
    total = {}
    with torch.inference_mode():
        golds = [decode_ar(q, ids, EOS, 40)["token_ids"] for ids in PROMPTS]
        banks, copies = world(golds * 3)
        for arm in ("00", "10"):
            cfg = replace(C.ARMS[arm], nodes=0)
            runs = [C.run(q, p, ids, banks, copies, EOS, 40, cfg, "store", C.ArmState()) for ids in PROMPTS]
            total[arm] = ([[r["draft"] for r in x["rounds"]] for x in runs], sum(x["counts"]["draft_forwards"] for x in runs))
    assert total["00"][0] == total["10"][0] and total["10"][1] <= total["00"][1]


def test_copy_statistics_learn_from_every_lookup():
    state = C.ArmState()
    before = state.expected("local4")
    for _ in range(200):
        state.learn("local4", 20)
    assert before < 7 and state.expected("local4") > 18
    again = C.ArmState(**json.loads(json.dumps(state.dump())))
    assert again.expected("local4") == state.expected("local4") and again.handoff.mode == "cost"


def test_workloads_come_from_the_repository_and_dev_is_disjoint():
    data, seeds, corpus, eos, models = R.workloads()
    assert {k: (len(a), len(b)) for k, (a, b) in data.items()} == {"math": (20, 100), "sum": (20, 60)}
    for dev, held in data.values():
        assert not {i for i, _ in dev} & {i for i, _ in held}
        assert not {tuple(t) for _, t in dev} & {tuple(t) for _, t in held}
    assert eos == {151643, 151645} and len(models) == 2


def test_experiment_runs_pauses_resumes_and_scores(tmp_path):
    q, p = llama(7), llama(3)
    q.config.vocab_size = 48
    rng = np.random.default_rng(5)
    prompts = [(f"x:{i}", rng.integers(0, 47, size=10).tolist()) for i in range(6)]
    data = dict(math=(prompts[:2], prompts[2:4]), sum=(prompts[:2], prompts[4:]))
    with torch.inference_mode():
        banks, copies = world([decode_ar(p, t, EOS, 24)["token_ids"] for _, t in prompts])
        whole, parts = tmp_path/"whole", tmp_path/"parts"
        whole.mkdir(), parts.mkdir()
        assert R.experiment(whole, data, banks, copies, EOS, 24, q, p, lambda: 1e9)
        calls = iter([1e9] * 5 + [0.] * 99)
        assert not R.experiment(parts, data, banks, copies, EOS, 24, q, p, lambda: next(calls))
        R.pack(parts)
        again = tmp_path/"again"
        again.mkdir()
        R.restore(again, parts/R.ARCHIVE)
        assert R.experiment(again, data, banks, copies, EOS, 24, q, p, lambda: 1e9)
    manifest = dict(revision="r", prompts={w: dict(eval=[i for i, _ in data[w][1]]) for w in data})
    for out in (whole, again):
        (out/"manifest.json").write_text(json.dumps(manifest))
        R.pack(out)
        rows = [json.loads(f.read_bytes()) for f in sorted((out/"sum_eval").glob("*.json"))]
        assert len(rows) == 2 and set(rows[0]["runs"]) == set(S.ARMS) == set(R.EVAL_ARMS)
        assert all(r["runs"][a]["tokens"] == r["runs"]["AR"]["tokens"] and not r["differs"] for r in rows for a in S.ARMS)
        score = S.score_workload(rows, draws=200)
        assert set(S.verdicts(dict(math=score, sum=score))) == {f"P{n}" for n in range(100, 106)}
