"""Cluster memory (memory_bank.ClusterBank) and the cluster suites, docs/MEMORY_E2E_PREDICTIONS.vi.md P19-P25."""

import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src")]

import benchmark_full_eval as E  # noqa: E402
from benchmark_dllm_ar32 import decode_ar  # noqa: E402
import frontier_e2e_core as F  # noqa: E402
import kaggle_pipeline as K  # noqa: E402
import memory_bank as mb  # noqa: E402
from test_generality import llama, write_bundle  # noqa: E402


def two_topic_corpus(n=12):
    """Prompts drawn from two disjoint token pools (A: 100-119, B: 200-219) plus a shared template."""
    rng = np.random.default_rng(1)
    corpus = []
    for i in range(n):
        pool = range(100, 120) if i % 2 == 0 else range(200, 220)
        words = rng.choice(list(pool), size=8, replace=False).tolist()
        corpus.append(dict(id=f"c:{i}", dataset="a" if i % 2 == 0 else "b", prompt_tokens=[1, 2] + words + [3],
                           output_tokens=[40 + (i % 2), i, 41 + (i % 2), i]))
    return corpus


def test_tfidf_rows_are_unit_and_ignore_rare_tokens():
    space = mb.TfidfSpace([[1, 2, 2, 5], [1, 2, 6], [7]])
    assert sorted(space.col) == [1, 2]                     # tokens in >= 2 prompts only
    cols, vals = space.row([2, 2, 1, 9])
    assert len(cols) == 2 and abs((vals ** 2).sum() - 1) < 1e-12
    assert vals[list(cols).index(space.col[2])] > vals[list(cols).index(space.col[1])]   # tf 2 > tf 1, same idf
    cols, vals = space.row([9, 10])
    assert len(cols) == 0 and len(vals) == 0


def test_tfidf_matches_scikit_learn():
    sk = pytest.importorskip("sklearn.feature_extraction.text")
    corpus = two_topic_corpus(20)
    prompts = [d["prompt_tokens"] for d in corpus]
    space = mb.TfidfSpace(prompts)
    vec = sk.TfidfVectorizer(token_pattern=r"\S+", sublinear_tf=True, min_df=2)
    X = vec.fit_transform([" ".join(map(str, p)) for p in prompts]).toarray()
    names = [int(t) for t in vec.get_feature_names_out()]
    vocab = sorted(space.col)
    for i, p in enumerate(prompts):
        cols, vals = space.row(p)
        mine = {vocab[c]: v for c, v in zip(cols.tolist(), vals.tolist())}
        theirs = {names[j]: X[i, j] for j in np.nonzero(X[i])[0]}
        assert mine.keys() == theirs.keys()
        assert max(abs(mine[t] - theirs[t]) for t in mine) < 1e-12


def test_kmeans_finds_the_two_topics_and_is_deterministic():
    corpus = two_topic_corpus()
    space = mb.TfidfSpace([d["prompt_tokens"] for d in corpus])
    csr = space.matrix([d["prompt_tokens"] for d in corpus])
    labels, centers = mb.kmeans(csr, space.dim, 2)
    topic = np.array([i % 2 for i in range(len(corpus))])
    assert (labels == topic).all() or (labels == 1 - topic).all()
    again, centers2 = mb.kmeans(csr, space.dim, 2)
    assert np.array_equal(labels, again) and np.allclose(centers, centers2)
    with pytest.raises(ValueError):
        mb.kmeans(space.matrix([corpus[0]["prompt_tokens"]]), space.dim, 2)


def test_cluster_bank_routes_prompts_and_keeps_outputs_in_their_cluster():
    corpus = two_topic_corpus()
    seeds = [[7, 8, 9], [7, 8, 10]]
    bank = mb.ClusterBank(F.Index, seeds, corpus, k=2)
    assert mb.cluster_k("mem_cluster2") == 2 and mb.cluster_k("mem_sim64") is None and mb.cluster_k(None) is None
    assert sorted(bank.sizes) == [6, 6]
    info = bank.describe(corpus)
    assert sorted(len(s) for s in info["by_dataset"]) == [1, 1] and len(info["labels_sha256"]) == 64
    a_cluster = int(bank.labels[0])
    expected = F.Index()                                  # seeds, then the cluster's outputs in corpus order
    for doc in seeds:
        expected.append([], doc)
    for d, lab in zip(corpus, bank.labels.tolist()):
        if lab == a_cluster:
            expected.append([], d["output_tokens"])
    assert bank.banks[a_cluster].table == expected.table
    prompt_a = [1, 2, 101, 103, 105, 107, 3]
    prompt_b = [1, 2, 201, 203, 205, 207, 3]
    assert bank.for_prompt(prompt_a) is bank.banks[a_cluster] and bank.last == a_cluster
    assert bank.route(prompt_b) == 1 - a_cluster
    bank.add_output(prompt_b, [55, 56, 57])               # resume path: no for_prompt first
    assert (55,) in bank.banks[1 - a_cluster].table and (55,) not in bank.banks[a_cluster].table
    with pytest.raises(TypeError):
        bank.append([], [1])


def test_cluster_suites_are_well_formed():
    for suite in E.CLUSTER_SUITES:
        arms, pairs = E.SUITES[suite]
        assert arms == E.CLUSTER_ARMS and arms[0] == E.REFERENCE
        assert all(a in arms and b in arms for a, b in pairs)
        assert suite in E.MEMORY_SUITES and E.PROMPTS_PER_DOMAIN[suite] == 100
    assert (E.suite_family("cluster_qwen"), E.suite_workload("cluster_qwen")) == ("qwen", "math")
    assert (E.suite_family("cluster_llama"), E.suite_workload("cluster_llama")) == ("llama", "math")
    assert (E.suite_family("cluster_code"), E.suite_workload("cluster_code")) == ("qwen", "code")
    assert "cluster_qwen" not in E.BUNDLE_SUITES and {"cluster_llama", "cluster_code"} <= set(E.BUNDLE_SUITES)
    E.register_memory_arms()
    assert F.ARMS["fixed2_stop+mem_cluster2"] is F.ARMS["fixed2_stop"]


def test_cluster_arm_is_lossless_and_learns_across_prompts():
    q, p = llama(7), llama(3)
    prompts = ([5, 8, 6, 9, 5, 8, 6, 9], [6, 9, 5, 8, 6, 9, 5, 8])
    with torch.inference_mode():
        golds = [decode_ar(p, ids, {47}, 24)["token_ids"] for ids in prompts]
    corpus = [dict(id=f"c:{i}", dataset="x", prompt_tokens=list(prompts[i % 2]) + [i], output_tokens=golds[i % 2])
              for i in range(4)]
    E.register_memory_arms()
    infer = E.make_infer(q, p, {47}, 24, E.RunState(), measure=False)
    bank = mb.ClusterBank(F.Index, [[5, 8, 6, 9, 1, 2]], corpus, k=2)
    with torch.inference_mode():
        for ids, gold in zip(prompts, golds):
            F.HANDOFF.clear()
            result = infer(ids, bank.for_prompt(ids), "fixed2_stop+mem_cluster2")
            assert result["tokens"] == gold
            E.remember(bank, ids, result["tokens"])


def test_pipeline_finds_the_bundles_by_family_and_workload(tmp_path):
    assert K.expand("K") == ["qwen_cluster", "code_cluster", "llama_cluster"]
    assert K.expand("A,B") == list(K.ORDER[:4]) and "llama_cluster" in K.GATED
    inputs = tmp_path/"kaggle"/"input"
    write_bundle((inputs/"a"/"pipeline"/"llama_corpus"/"x").mkdir(parents=True) or
                 inputs/"a"/"pipeline"/"llama_corpus"/"x"/"memory_corpus.zip")
    write_bundle((inputs/"b").mkdir(parents=True) or inputs/"b"/"memory_corpus.zip", family="qwen", workload="code")
    write_bundle((inputs/"c").mkdir(parents=True) or inputs/"c"/"memory_corpus.zip", family="qwen", workload="code")
    write_bundle((inputs/"d").mkdir(parents=True) or inputs/"d"/"memory_corpus.zip", family="qwen",
                 workload="math", smoke=True)
    assert K.find_bundle([inputs], "llama", "math").parent.name == "x"
    assert K.find_bundle([inputs], "qwen", "code") is not None        # identical copies count once
    assert K.find_bundle([inputs, None], "qwen", "math") is None        # smoke runs never count
    write_bundle(inputs/"c"/"memory_corpus.zip", family="qwen", workload="code", drop="gsm8k_train:3")
    with pytest.raises(ValueError):
        K.find_bundle([inputs], "qwen", "code")
    root = tmp_path/"work"
    args = SimpleNamespace(hours=11.0, started=__import__("time").perf_counter(), revision="a" * 40, input="/in",
                           bundles=inputs)
    cmd = K.command_for("llama_cluster", args, root, None, ROOT/"scripts")
    assert cmd[cmd.index("--suite") + 1] == "cluster_llama" and "/a/pipeline/" in Path(cmd[cmd.index("--bundle") + 1]).as_posix()
    cmd = K.command_for("qwen_cluster", args, root, None, ROOT/"scripts")
    assert cmd[cmd.index("--suite") + 1] == "cluster_qwen" and "--bundle" not in cmd
    args.bundles = tmp_path/"nothing"
    with pytest.raises(RuntimeError):
        K.command_for("llama_cluster", args, root, None, ROOT/"scripts")


def test_report_judges_the_cluster_suites():
    import memory_e2e_report as R
    rows = []
    for i in range(20):
        d = ("math500", "gsm8k")[i % 2]
        runs = {}
        for arm, wall, q in (("target_ar", 300, 0), ("fixed2_stop", 100, 40), ("fixed2_stop+mem_all", 92, 35),
                             ("fixed2_stop+mem_sim64", 95, 37), ("fixed2_stop+mem_cluster2", 91, 34)):
            runs[arm] = dict(tokens=[1] * 10, counts=dict(wall_ms=wall, draft_forwards=q, rounds=5,
                                                          memory_select_ms=0.2 if "cluster" in arm else 0))
        rows.append(dict(dataset=d, prompt=f"{d}:{i}", runs=runs, exact={a: True for a in runs}))
    stats = {a: R.arm_stats(rows, a) for a in rows[0]["runs"]}
    for suite in E.CLUSTER_SUITES:
        checks = R.predictions_cluster(rows, stats, suite)
        assert checks and all(isinstance(c["held"], bool) for c in checks)
        json.dumps(checks)


def test_renamed_and_unpacked_bundles_are_found_and_load(tmp_path):
    from zipfile import ZipFile
    inputs = tmp_path/"input"
    renamed = write_bundle((inputs/"ds").mkdir(parents=True) or inputs/"ds"/"memory_corpus_llama.zip")
    unpacked = inputs/"ds"/"memory_corpus_code"
    unpacked.mkdir()
    with ZipFile(write_bundle(tmp_path/"code.zip", family="qwen", workload="code")) as z:
        z.extractall(unpacked)
    assert K.find_bundle([inputs], "llama", "math") == renamed
    assert K.find_bundle([inputs], "qwen", "code") == unpacked
    assert mb.load_bundle(unpacked)[3] == mb.load_bundle(tmp_path/"code.zip")[3]
    assert mb.load_bundle(renamed)[0]["family"] == "llama"
