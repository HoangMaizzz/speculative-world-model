"""Review round 2 runs (docs/MEMORY_E2E_PREDICTIONS.vi.md, P34-P42): Staged-SD-style chain and static store, fake
candidates, Ouroboros with the corpus, the mixed holdout, the FP32 pair, the FP16 audit, and the two pipeline groups."""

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
import fp16_audit as A  # noqa: E402
import frontier_e2e_core as F  # noqa: E402
import kaggle_pipeline as K  # noqa: E402
import memory_bank as mb  # noqa: E402
from ouro_qwen import corpus_pool  # noqa: E402
from ouroboros_reference.cache_engine import CacheEngine  # noqa: E402
from test_generality import llama  # noqa: E402

PROMPTS = ([5, 8, 6, 9, 5, 8, 6, 9], [6, 9, 5, 8, 6, 9, 5, 8], [3, 4, 3, 4, 5, 6])


@pytest.fixture(autouse=True)
def tiny_setup(monkeypatch):
    torch.set_num_threads(1)
    monkeypatch.setattr(F, "FAKE_RANGE", (20, 46))     # the tiny models have 48 tokens, EOS 47
    yield
    F.HANDOFF.clear()


def corpus_with(gold, seed=0, docs=40):
    rng = np.random.default_rng(seed)
    corpus = F.Index()
    corpus.append([], list(gold) * 2)
    for _ in range(docs):
        corpus.append([], rng.integers(0, 47, size=24).tolist())
    return corpus


def test_review_suites_are_well_formed():
    E.register_memory_arms()
    for suite in E.REVIEW2_SUITES:
        arms, pairs = E.SUITES[suite]
        assert arms[0] == E.REFERENCE and len(set(arms)) == len(arms)
        assert all(a in arms and b in arms for a, b in pairs)
        assert suite in E.MEMORY_SUITES
        for arm in arms:
            name = E.drafter_of(arm)[1]
            assert name == "target_ar" or name in E.OURO or E.settings_name(arm) in F.ARMS, arm
            if "+" in name and name not in E.OURO and E.drafter_of(arm)[0] is None:
                assert F.ARMS[name] is F.ARMS[mb.memory_base(name)[0]], arm
    assert F.ARMS["chain_store"].chain and F.ARMS["chain_store"].sources == "store"
    assert F.ARMS["fuse_fake"].fake == (3, 1.) and not F.ARMS["fuse_store"].chain
    assert {"staged_llama", "holdout_mixed"} <= set(E.BUNDLE_SUITES)
    assert E.suite_family("staged_llama") == "llama" and E.suite_workload("holdout_mixed") == "mixed"


def test_chain_store_fake_arms_are_lossless_and_shaped():
    q, p = llama(7), llama(3)
    infer = E.make_infer(q, p, {47}, 32, E.RunState(), measure=False)
    with torch.inference_mode():
        for ids in PROMPTS:
            gold = decode_ar(p, ids, {47}, 32)["token_ids"]
            results = {}
            for arm in ("fuse_only+mem_all", "chain+mem_all", "chain_store+mem_frozen", "fuse_store+mem_frozen",
                        "fuse_fake+mem_all"):
                E.register_memory_arms()
                results[arm] = infer(ids, corpus_with(gold), arm)
                assert results[arm]["tokens"] == gold, arm
            # A chain packs one candidate per node: never more nodes than the draft horizon allows.
            for arm in ("chain+mem_all", "chain_store+mem_frozen"):
                assert results[arm]["counts"]["peak_q_candidate_nodes"] <= F.DRAFT - 1
            # Fake candidates change which paths Q checks, never Q's greedy drafts.
            drafts = lambda r: [x["draft"] for x in r["rounds"]]  # noqa: E731
            assert drafts(results["fuse_fake+mem_all"]) == drafts(results["fuse_only+mem_all"])
            assert drafts(results["chain+mem_all"]) == drafts(results["fuse_only+mem_all"])


def test_fake_competitors_add_m_wrong_candidates():
    index = F.Index()
    index.append([], [1, 2, 3, 1, 2, 4])
    fake = F.FakeCompetitors(index, 3, 1.)
    n, plain = index.hits((1, 2))
    m, hits = fake.hits((1, 2))
    assert m == n and hits[:len(plain)] == list(plain) and len(hits) == len(plain) + 3
    assert all(w == plain[0][1] for _, w in hits[len(plain):])
    assert all(20 <= t < 46 for t, _ in hits[len(plain):])
    assert fake.hits((9, 9, 9)) == index.hits((9, 9, 9))       # no hit, no fake
    assert F.fake_token((1, 2), 0) == F.fake_token((1, 2), 0) != F.fake_token((1, 2), 1)


def test_store_sources_ignore_history_and_rejections():
    """With sources='store' an empty corpus gives Q nothing to check: one Q packet per drafted token."""
    q, p = llama(7), llama(3)
    infer = E.make_infer(q, p, {47}, 24, E.RunState(), measure=False)
    ids = [5, 8, 6, 9, 5, 8, 6, 9, 5, 8, 6, 9]
    with torch.inference_mode():
        E.register_memory_arms()
        store = infer(ids, F.Index(), "fuse_store+mem_frozen")
        full = infer(ids, F.Index(), "fuse_only+mem_all")
    assert store["tokens"] == full["tokens"]
    assert store["counts"]["tree_nodes"] == 0
    assert store["counts"]["draft_forwards"] >= full["counts"]["draft_forwards"]


def test_frozen_bank_never_learns_outputs():
    bank = F.Index()
    bank.append([], [1, 2, 3])
    bank.frozen = True
    before = {k: dict(v) for k, v in bank.table.items()}
    E.remember(bank, [9], [4, 5, 6])
    assert {k: dict(v) for k, v in bank.table.items()} == before
    open_bank = F.Index()
    E.remember(open_bank, [9], [4, 5, 6])
    assert open_bank.table


def test_corpus_pool_follows_the_ouroboros_rules():
    docs = [[1, 2, 3, 4, 5, 6, 7, 8], [1, 2, 3, 4, 5, 6, 7, 9]] + [[1] + [10 + i] * 6 for i in range(25)]
    pool = corpus_pool(docs)
    assert pool.token_map[1][-1] == tuple([34] * 6)            # newest phrase last
    assert len(pool.token_map[1]) == 20                        # window of 20 per key
    assert all(len(t) == 6 for row in pool.token_map.values() for t in row)
    assert pool.token_map[2] == [(3, 4, 5, 6, 7, 8), (3, 4, 5, 6, 7, 9)]
    again = corpus_pool([[1, 2, 3, 4, 5, 6, 7, 8], [5, 5], [1, 2, 3, 4, 5, 6, 7, 8]])
    assert again.token_map[1] == [(2, 3, 4, 5, 6, 7)]          # a repeated phrase is kept once


def test_ouroboros_with_the_corpus_is_lossless_and_keeps_its_pool():
    q, p = llama(7), llama(3)
    ids = [5, 8, 6, 9, 5, 8, 6, 9]
    with torch.inference_mode():
        gold = decode_ar(p, ids, {47}, 32)["token_ids"]
    state = E.RunState(ouro=CacheEngine(7, 20), ouro_mem=corpus_pool([gold * 2]))
    infer = E.make_infer(q, p, {47}, 32, state, measure=False)
    with torch.inference_mode():
        result = infer(ids, F.Index(), "ouro4_hist+mem_all")
    assert result["tokens"] == gold and not state.ouro.token_map
    restored = E.RunState(ouro=CacheEngine(7, 20), ouro_mem=CacheEngine(7, 20))
    restored.load(state.dump())
    assert restored.ouro_mem.token_map == state.ouro_mem.token_map


def test_random_partition_keeps_sizes_and_routing():
    rng = np.random.default_rng(1)
    corpus = [dict(prompt_tokens=list(rng.integers(0, 8, 12)) if i % 2 else list(rng.integers(30, 38, 12)),
                   output_tokens=[i, i + 1], dataset="a" if i % 2 else "b") for i in range(40)]
    seeds = [[1, 2, 3]]
    real = mb.ClusterBank(F.Index, seeds, corpus, k=2)
    rand = mb.ClusterBank(F.Index, seeds, corpus, k=2, shuffle=0)
    assert sorted(real.sizes) == sorted(rand.sizes) and real.sizes == rand.sizes
    assert not np.array_equal(real.labels, rand.labels)
    for d in corpus[:6]:
        assert real.route(d["prompt_tokens"]) == rand.route(d["prompt_tokens"])
    assert mb.cluster_k("mem_rand2") == 2 and mb.random_partition("mem_rand2")
    assert not mb.random_partition("mem_cluster2") and rand.describe(corpus)["shuffle"] == 0


def test_prefixed_pair_runs_with_its_own_models():
    q, p, q2, p2 = llama(7), llama(3), llama(8), llama(4)
    infer = E.make_infer(q, p, {47}, 24, E.RunState(), measure=False, pairs={"fp16": (q2, p2)})
    ids = [5, 8, 6, 9, 5, 8]
    with torch.inference_mode():
        gold, gold2 = (decode_ar(m, ids, {47}, 24)["token_ids"] for m in (p, p2))
        assert gold != gold2
        assert infer(ids, F.Index(), "target_ar")["tokens"] == gold
        assert infer(ids, F.Index(), "fp16:target_ar")["tokens"] == gold2
        E.register_memory_arms()
        assert infer(ids, corpus_with(gold2), "fp16:fuse_only+mem_all")["tokens"] == gold2


def test_plan_mixed_follows_the_order(monkeypatch):
    import json
    config = json.loads(E.HOLDOUT_CONFIG.read_text())
    sizes = config["dataset_sizes"]
    monkeypatch.setattr(E, "eval_rows", lambda domain, revisions: [f"{domain} {i}" for i in range(sizes[domain])])

    class Tok:
        def apply_chat_template(self, messages, tokenize, add_generation_prompt):
            text = messages[0]["content"]
            return [len(text), int(text.split()[1])]

    prompts = E.plan_mixed(Tok(), {}, set())
    assert [x["id"] for x in prompts] == config["order"] and len(prompts) == 300
    assert {x["dataset"] for x in prompts} == set(E.HOLDOUT_DOMAINS)
    with pytest.raises(ValueError):
        E.plan_mixed(Tok(), {}, {config["order"][5]})
    assert all(i not in config["historical"][d] for d in E.HOLDOUT_DOMAINS for i in config[d])


def test_plan_keeps_the_first_prompts_per_domain(monkeypatch):
    import json
    config = json.loads(E.CONFIG.read_text())
    monkeypatch.setattr(E, "eval_rows", lambda domain, revisions: [f"{domain} {i}" for i in range(
        config["dataset_sizes"][domain])])

    class Tok:
        def apply_chat_template(self, messages, tokenize, add_generation_prompt):
            return [int(messages[0]["content"].split()[1])]

    prompts = E.plan(Tok(), {}, set(), E.CONFIG, per_domain=50)
    assert len(prompts) == 100
    assert [x["id"] for x in prompts[:4]] == [f"math500:{config['math500'][0]}", f"gsm8k:{config['gsm8k'][0]}",
                                              f"math500:{config['math500'][1]}", f"gsm8k:{config['gsm8k'][1]}"]


def test_results_are_grouped_by_every_dataset():
    from retrieval_ouro_report import paired
    import json
    from zipfile import ZipFile
    prompts = [dict(id=f"{d}:{i}", dataset=d, prompt_tokens=[i + 1, 3])
               for i, d in enumerate(("humaneval", "math500", "mbpp", "gsm8k"))]
    manifest = dict(revision="r" * 40, suite="holdout_mixed", arms=list(E.HOLDOUT_ARMS), prompts=prompts, max_new=8)

    def infer(prompt, bank, arm, limit=8):
        return dict(tokens=[prompt[0], 2], counts=dict(wall_ms=10. if arm == "target_ar" else 5.), rounds=[])

    with TemporaryDirectory() as tmp:
        out = Path(tmp)
        (out/"rows").mkdir()
        rows, done = E.evaluate(out, manifest, {a: F.Index() for a in manifest["arms"]}, infer, paired)
        summary = json.loads(ZipFile(out/E.ARCHIVE).read("summary.json"))
    assert done and set(summary["groups"]) == {"all", "humaneval", "math500", "mbpp", "gsm8k"}


@pytest.mark.parametrize("tree", [True, False])
def test_audit_packets_reproduce_sequential_logits(tree):
    model = llama(5)
    prompt = [5, 8, 6, 9, 5, 8, 6, 9, 3]
    with torch.inference_mode():
        tokens, reference = A.sequential(model, prompt, 40)
        other = A.packed_logits(model, prompt, tokens, reference, tree=tree)
    assert other.shape == reference.shape
    result = A.compare(reference, other)
    assert all(result["agree"]) and max(result["max_abs"]) < 1e-4
    summary = A.summarize([dict(prompt="x", **result)])
    assert summary["positions"] == 40 and summary["argmax_flips"] == 0


def test_pipeline_groups_and_commands():
    assert K.expand("R1") == ["staged", "long", "audit"]
    assert K.expand("R2") == ["holdout", "fp32", "llama_staged"]
    args = SimpleNamespace(hours=11.0, started=__import__("time").perf_counter(), revision="a" * 40, input="/in",
                           bundles=None)
    root = Path("/tmp/w")
    long = K.command_for("long", args, root, None, ROOT/"scripts")
    assert long[long.index("--max-new") + 1] == "512" and long[long.index("--suite") + 1] == "long"
    staged = K.command_for("staged", args, root, None, ROOT/"scripts")
    assert staged[staged.index("--max-new") + 1] == "256" and "--bundle" not in staged
    audit = K.command_for("audit", args, root, None, ROOT/"scripts")
    assert audit[2].endswith("kaggle_audit.py")
    with pytest.raises(RuntimeError):
        K.command_for("holdout", args, root, None, ROOT/"scripts")    # no code bundle attached
    assert "llama_staged" in K.GATED and "holdout" not in K.GATED


def test_audit_done_needs_a_finished_result(tmp_path):
    import json
    assert not K.done("audit", tmp_path)
    (tmp_path/"audit_results.json").write_text(json.dumps(dict(finished=False)))
    assert not K.done("audit", tmp_path)
    (tmp_path/"audit_results.json").write_text(json.dumps(dict(finished=True)))
    assert K.done("audit", tmp_path)


@pytest.mark.parametrize("n", [3, 5, 6, 9])
def test_williams_order_balances_slot_and_predecessor(n):
    from collections import Counter
    rows = E.williams(n)
    assert all(sorted(r) == list(range(n)) for r in rows)
    slots = Counter((j, r[j]) for r in rows for j in range(n))
    assert len(set(slots.values())) == 1 and len(slots) == n * n
    pairs = Counter((r[j], r[j + 1]) for r in rows for j in range(n - 1))
    assert len(pairs) == n * (n - 1) and len(set(pairs.values())) == 1
    arms = [f"a{i}" for i in range(n)]
    assert sorted(E.arm_order(4, arms, balanced=True)) == sorted(arms)
    assert E.arm_order(4, arms) == E.arm_order(4, arms, balanced=False)


def test_eagle_group_and_commands(tmp_path):
    import json
    from zipfile import ZipFile
    assert K.expand("E") == ["eagle_ours", "eagle3"]
    assert {"eagle_ours", "eagle3"} <= set(K.GATED)
    E.register_memory_arms()
    arms, pairs = E.SUITES["eagle_ref"]
    assert arms == E.EAGLE_REF_ARMS and E.suite_family("eagle_ref") == "llama" and "eagle_ref" in E.BUNDLE_SUITES
    bundles = tmp_path/"bundles"
    bundles.mkdir()
    with ZipFile(bundles/"llama.zip", "w") as z:
        z.writestr("manifest.json", json.dumps(dict(protocol="memory-bundle-v2", family="llama", workload="math",
                                                    finished=True)))
        z.writestr("outputs.jsonl", "{}\n")
    args = SimpleNamespace(hours=11.0, started=__import__("time").perf_counter(), revision="a" * 40, input="/in",
                           bundles=str(bundles))
    root = tmp_path/"work"
    with pytest.raises(RuntimeError):
        K.command_for("eagle3", args, root, None, ROOT/"scripts")        # eagle_ours not finished yet
    archive = K.stage_dir(root, "eagle_ours")/"full_eval_200_x"/K.ARCHIVE
    archive.parent.mkdir(parents=True)
    archive.write_bytes(b"zip")
    cmd = K.command_for("eagle3", args, root, None, ROOT/"scripts")
    assert cmd[2].endswith("kaggle_eagle3.py") and cmd[cmd.index("--prompts") + 1] == str(archive)
    assert cmd[cmd.index("--bundle") + 1].endswith("llama.zip")
    ours = K.command_for("eagle_ours", args, root, None, ROOT/"scripts")
    assert ours[ours.index("--suite") + 1] == "eagle_ref" and "--bundle" in ours
    assert not K.done("eagle3", tmp_path)
    (tmp_path/"eagle3_results.json").write_text(json.dumps(dict(finished=True)))
    assert K.done("eagle3", tmp_path)
