from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"scripts"))

import memory_corpus as mc  # noqa: E402
import memory_replay as mr  # noqa: E402
import memory_scaling_analysis as msa  # noqa: E402


def test_plan_is_deterministic_interleaved_and_mbpp_last():
    pools = {"gsm8k_train": [(f"g:{i}", f"q{i}") for i in range(20)],
             "math_train": [(f"m:{i}", f"p{i}") for i in range(20)]}
    mbpp = [(f"b:{i}", f"t{i}") for i in range(5)]
    a = mc.plan(pools, {"gsm8k_train": 6, "math_train": 6}, mbpp)
    b = mc.plan(pools, {"gsm8k_train": 6, "math_train": 6}, list(reversed(mbpp)))
    assert a == b
    assert [p["dataset"] for p in a[:4]] == ["gsm8k_train", "math_train", "gsm8k_train", "math_train"]
    assert [p["dataset"] for p in a[-5:]] == ["mbpp"] * 5
    assert len({p["id"] for p in a}) == len(a) == 17


def test_plan_rejects_short_pools_and_duplicates():
    with pytest.raises(ValueError):
        mc.plan({"gsm8k_train": [("g:0", "q")]}, {"gsm8k_train": 2})
    with pytest.raises(ValueError):
        mc.plan({"gsm8k_train": [("x", "q")]}, {"gsm8k_train": 1}, [("x", "t")])


def test_trim_and_left_pad():
    assert mc.trim([5, 6, 151645, 9, 9], {151645, 151643}, 151643) == ([5, 6, 151645], True)
    assert mc.trim([5, 6, 151643, 151643], {151645}, 151643) == ([5, 6], False)
    ids, mask, width = mc.left_pad([[1, 2, 3], [4]], 0)
    assert width == 3 and ids == [[1, 2, 3], [0, 0, 4]] and mask == [[1, 1, 1], [0, 0, 1]]


def test_mbpp_prompt_lists_the_asserts():
    text = mc.mbpp_text({"text": "Write f. ", "test_list": ["assert f(1) == 2", "assert f(2) == 3"]})
    assert text == "Write f.\nYour code should pass these tests:\n\nassert f(1) == 2\nassert f(2) == 3"


def _toy(draft):
    manifest = {"eos": [99], "draft_length": 16, "max_new": 64}
    rounds = [dict(offset=0, draft=list(draft), main_accepted=len(draft), emitted=list(draft) + [7], q_packets=0)]
    return manifest, [dict(id="toy", pre=(1, 2, 3), y=tuple(draft) + (7,), rounds=rounds)]


def test_replay_counts_one_packet_per_token_without_memory_and_fewer_with_it():
    draft = (40, 41, 42, 43, 44, 45)
    manifest, data = _toy(draft)
    assert mr.replay(manifest, data, seeds=[], own_recent=0, cross=False) == len(draft)
    with_memory = mr.replay(manifest, data, seeds=[(1, 2, 3) + draft], own_recent=0, cross=False)
    assert with_memory < len(draft)


def test_selection_modes():
    data = [dict(pre=(1, 2, 3, 10), y=(50,)), dict(pre=(1, 2, 3, 11), y=(51,)), dict(pre=(1, 2, 3, 10, 12), y=(52,))]
    pool = [dict(prompt=(1, 2, 3, 10, 12), output=(60,)), dict(prompt=(1, 2, 3, 20), output=(61,))]
    sig = msa.signature_fn([d["prompt"] for d in pool] + [ex["pre"] for ex in data], share=0.9)
    assert sig((1, 2, 3, 10)) == frozenset({10})
    similar = msa.make_select(data, pool, 1, "similar", sig)
    assert similar(2) == [(60,)]
    recent = msa.make_select(data, pool, 2, "recent", sig)
    assert recent(2) == [(50,), (51,)]
    rnd = msa.make_select(data, pool, 2, "random", sig)
    assert len(rnd(1)) == 2
    assert msa.jaccard(frozenset({1, 2}), frozenset({2, 3})) == pytest.approx(1 / 3)
