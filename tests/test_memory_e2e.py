import gzip
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))

import benchmark_full_eval as bfe  # noqa: E402
import memory_bank as mb  # noqa: E402
from retrieval_alignment_core import Index  # noqa: E402


def test_memory_suite_definition():
    arms, pairs = bfe.SUITES["memory"]
    assert arms[0] == bfe.REFERENCE and len(set(arms)) == len(arms)
    assert all(a in arms and b in arms for a, b in pairs)
    assert bfe.settings_name("fixed2_stop+mem_sim128") == "fixed2_stop"
    assert mb.memory_base("fuse_stop+mem_all") == ("fuse_stop", "mem_all")
    assert mb.memory_base("fixed2_stop") == ("fixed2_stop", None)


def test_pinned_corpus_loads_math_and_gsm_only():
    docs = mb.load_corpus()
    assert len(docs) == 3000
    assert {d["dataset"] for d in docs} == {"gsm8k_train", "math_train"}


def test_corpus_checksum_is_enforced(tmp_path):
    bad = tmp_path/"c.jsonl.gz"
    bad.write_bytes(gzip.compress(b'{"id":"x","dataset":"math_train","prompt_tokens":[1],"output_tokens":[2]}\n'))
    with pytest.raises(ValueError):
        mb.load_corpus(bad)


def test_select_bank_picks_similar_documents_and_learns_own_outputs():
    corpus = [dict(prompt_tokens=[1, 2, 50, 51], output_tokens=[7, 7]),
              dict(prompt_tokens=[1, 2, 60, 61], output_tokens=[8, 8])]
    common = mb.common_tokens([[1, 2, 50, 51], [1, 2, 60, 61], [1, 2, 50, 70]], share=0.9)
    bank = mb.SelectBank(Index, seeds=[[3, 4]], corpus=corpus, common=common, k=1)
    built = bank.for_prompt([1, 2, 50, 70])
    assert bank.last == [0] and built.hits((7,))[0] == 1
    bank.add_output([1, 2, 90, 91], [9, 9])
    bank.for_prompt([1, 2, 90, 91])
    assert bank.last == [2]
    with pytest.raises(TypeError):
        bank.append([], [1])


def test_evaluate_runs_select_banks_and_times_selection(tmp_path):
    arms, _ = bfe.SUITES["memory"]
    prompts = [dict(id=f"gsm8k:{i}", dataset="gsm8k", prompt_tokens=[1, 2, 10 + i]) for i in range(3)]
    manifest = dict(arms=list(arms), prompts=prompts, max_new=8, suite="memory")
    corpus = [dict(prompt_tokens=[1, 2, 10], output_tokens=[5, 6])]
    banks = {a: mb.SelectBank(Index, [[3]], corpus, frozenset({1, 2})) if a.endswith("mem_sim128") else Index()
             for a in arms}
    seen = []

    def infer(prompt, bank, arm):
        seen.append((arm, type(bank).__name__))
        return dict(tokens=[4, 5], counts=dict(wall_ms=10.0, draft_forwards=1, rounds=1), rounds=[])

    (tmp_path/"rows").mkdir()
    rows, finished = bfe.evaluate(tmp_path, manifest, banks, infer, lambda *a, **k: {})
    assert finished and len(rows) == 3
    assert all(kind in ("Index", "LazyIndex") for _, kind in seen)
    sim = [r["runs"]["fixed2_stop+mem_sim128"]["counts"] for r in rows]
    assert all(c["wall_ms"] >= 10.0 and "memory_select_ms" in c for c in sim)
    assert len(banks["fixed2_stop+mem_sim128"].items) == 1 + 3
    again, _ = bfe.evaluate(tmp_path, manifest, {a: mb.SelectBank(Index, [[3]], corpus, frozenset({1, 2}))
                                                 if a.endswith("mem_sim128") else Index() for a in arms},
                            infer, lambda *a, **k: {})
    assert [r["prompt"] for r in again] == [p["id"] for p in prompts]


def test_lazy_index_matches_a_rebuilt_index():
    import random
    rng = random.Random(3)
    docs = [[rng.randrange(12) for _ in range(rng.randrange(5, 40))] for _ in range(30)]
    seeds, corpus = docs[:2], [dict(prompt_tokens=[1, 2, i], output_tokens=d) for i, d in enumerate(docs[2:])]
    common = mb.common_tokens([c["prompt_tokens"] for c in corpus], share=0.9)
    lazy = mb.SelectBank(Index, seeds, corpus, common, k=7, lazy=True)
    eager = mb.SelectBank(Index, seeds, corpus, common, k=7, lazy=False)
    for prompt in ([1, 2, 3], [1, 2, 9], [5, 6]):
        a, b = lazy.for_prompt(prompt), eager.for_prompt(prompt)
        assert lazy.last == eager.last
        keys = list(b.table) + [(99,), (3, 99)]
        for key in keys:
            assert a.hits(key) == b.hits(key)
            assert (key in a.table) == (key in b.table)
    lazy.add_output([1, 2, 77], [4, 4, 4])
    eager.add_output([1, 2, 77], [4, 4, 4])
    assert lazy.for_prompt([1, 2, 77]).hits((4,)) == eager.for_prompt([1, 2, 77]).hits((4,))
    assert mb.select_k("mem_sim64") == 64 and mb.select_k("mem_all") is None
