"""Generality checks: Llama pair, code workload, retrieval baselines with memory, Kaggle stage queue."""

import json
from pathlib import Path
import pickle
import shutil
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from zipfile import ZipFile

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"scripts"))

import benchmark_full_eval as E  # noqa: E402
from benchmark_dllm_ar32 import decode_ar  # noqa: E402
import frontier_e2e_core as F  # noqa: E402
import kaggle_pipeline as K  # noqa: E402
import make_code_eval_config as C  # noqa: E402
import memory_bank as mb  # noqa: E402
import memory_corpus as mc  # noqa: E402
import model_families as MF  # noqa: E402

SEED_ZIP = Path("/home/claude/x/w32_frontier_feedback_v2/output/retrieval_alignment_kaggle_input.zip")


def llama(seed, vocab=48, eos=47):
    torch.manual_seed(seed)
    cfg = LlamaConfig(vocab_size=vocab, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256, eos_token_id=eos,
                      rope_scaling={"rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0,
                                    "high_freq_factor": 4.0, "original_max_position_embeddings": 64})
    cfg._attn_implementation = "sdpa"
    return LlamaForCausalLM(cfg).eval()


@pytest.fixture(autouse=True)
def one_thread():
    torch.set_num_threads(1)


# ---- suites -------------------------------------------------------------------------------------------------

def test_new_suites_are_well_formed():
    for suite in ("memory_llama", "memory_code", "related_mem"):
        arms, pairs = E.SUITES[suite]
        assert arms[0] == E.REFERENCE and len(set(arms)) == len(arms)
        assert all(a in arms and b in arms for a, b in pairs)
        assert suite in E.MEMORY_SUITES and E.PROMPTS_PER_DOMAIN[suite] == 100
        for arm in arms:
            base, mode = mb.memory_base(arm)
            assert base == "target_ar" or base in F.ARMS or base in E.P_ONLY
            assert mode in (None, "mem_all") or mb.select_k(mode)
    assert E.suite_family("memory_llama") == "llama" and E.suite_workload("memory_llama") == "math"
    assert E.suite_family("memory_code") == "qwen" and E.suite_workload("memory_code") == "code"
    assert E.suite_family("related_mem") == "qwen" and E.suite_workload("related_mem") == "math"
    assert E.SUITE_CONFIG["memory_code"] == E.CODE_CONFIG and E.SUITE_CONFIG["memory_llama"] == E.CONFIG
    E.register_memory_arms()
    assert F.ARMS["fixed2_stop+mem_sim64"] is F.ARMS["fixed2_stop"]
    assert "suffix_decoding+mem_all" not in F.ARMS


def test_code_eval_config_is_reproducible_and_disjoint():
    stored = json.loads((ROOT/"configs/full_eval_code_200.json").read_text())
    assert stored == json.loads(json.dumps(C.build()))
    for domain, size in stored["dataset_sizes"].items():
        ids, seeds = stored[domain], stored["seeds"][domain]
        assert len(set(ids)) == 100 and len(set(seeds)) == 8
        assert not set(ids) & set(seeds)
        assert all(0 <= i < size for i in ids + seeds)


def test_plan_reads_the_workload_domains(monkeypatch):
    texts = {"humaneval": [f"he{i}" for i in range(164)], "mbpp": [f"mb{i}" for i in range(500)]}
    monkeypatch.setattr(E, "eval_rows", lambda domain, revisions: texts[domain])
    tok = SimpleNamespace(apply_chat_template=lambda msgs, **k: [len(msgs[0]["content"]), 1, 2])
    prompts = E.plan(tok, {}, set(), E.CODE_CONFIG, MF.WORKLOADS["code"]["domains"])
    assert len(prompts) == 200
    assert [p["dataset"] for p in prompts[:4]] == ["humaneval", "mbpp", "humaneval", "mbpp"]
    config = json.loads(E.CODE_CONFIG.read_text())
    assert prompts[0]["id"] == f"humaneval:{config['humaneval'][0]}"
    with pytest.raises(ValueError):
        E.plan(tok, {}, {prompts[3]["id"]}, E.CODE_CONFIG, ("humaneval", "mbpp"))


def test_humaneval_and_mbpp_texts():
    assert MF.humaneval_text({"prompt": "def f(x):\n    \"\"\"Add one.\"\"\"\n"}).startswith(
        "Complete the following Python function:\n\n```python\ndef f(x):")
    assert mc.mbpp_text is MF.mbpp_text


# ---- corpus stage -------------------------------------------------------------------------------------------

@pytest.mark.skipif(not SEED_ZIP.is_file(), reason="pinned seed data not in this workspace")
def test_math_seed_plan_takes_the_pinned_seed_ids(monkeypatch):
    monkeypatch.setattr(mc, "eval_rows", lambda domain, revisions: [f"{domain}-{i}" for i in range(2000)])
    seeds, excluded = mc.seed_plan("math", str(SEED_ZIP), {})
    from benchmark_online_corpus import load_data
    data = load_data(str(SEED_ZIP))
    expected, seen = [], {}
    for r in data["corpus"]:
        d = r["id"].split(":")[0]
        if seen.get(d, 0) < 8:
            seen[d] = seen.get(d, 0) + 1
            expected.append(r["id"])
    assert [s["id"] for s in seeds] == expected
    assert [d for d in E.seed_documents(data)] == [r["token_ids"] for r in data["corpus"] if r["id"] in expected]
    assert len(seeds) == 16 and {s["role"] for s in seeds} == {"seed"}
    assert seeds[0]["text"] == f"{seeds[0]['dataset']}-{seeds[0]['id'].split(':')[1]}"
    assert len(excluded) == 150


def test_code_seed_plan_and_pools(monkeypatch):
    monkeypatch.setattr(mc, "eval_rows", lambda domain, revisions: [f"{domain}-{i}" for i in range(600)])
    seeds, excluded = mc.seed_plan("code", None, {})
    config = json.loads(E.CODE_CONFIG.read_text())
    assert [s["id"] for s in seeds] == [f"humaneval:{i}" for i in config["seeds"]["humaneval"]] + \
        [f"mbpp:{i}" for i in config["seeds"]["mbpp"]]
    assert excluded == [s["id"] for s in seeds]
    pools = {"self_oss": [(f"self_oss:{i}", f"t{i}") for i in range(100)]}
    mbpp = [(f"mbpp_train:{i}", f"m{i}") for i in range(5)]
    order = mc.plan(pools, {"self_oss": 10}, mbpp)
    assert [p["dataset"] for p in order] == ["self_oss"] * 10 + ["mbpp"] * 5


def write_bundle(path, *, finished=True, smoke=False, family="llama", workload="math", drop=None):
    seeds = [dict(id=f"{d}:{i}", dataset=d, role="seed", prompt_tokens=[1, i], output_tokens=[5, i, 9])
             for d in ("math500", "gsm8k") for i in range(8)]
    memory = [dict(id=f"gsm8k_train:{i}", dataset="gsm8k_train", role="memory", prompt_tokens=[1, 2, i],
                   output_tokens=[6, i] if i else []) for i in range(4)]
    records = [r for r in seeds + memory if r["id"] != drop]
    manifest = dict(protocol="memory-bundle-v2", finished=finished, smoke=smoke, family=family, workload=workload,
                    eos=[9], excluded_ids=["math500:99"], seed_ids=[s["id"] for s in seeds],
                    prompts=[dict(id=r["id"]) for r in seeds + memory], target=dict(name="t", revision="r"),
                    models={"t": "r", "d": "s"}, datasets={})
    with ZipFile(path, "w") as z:
        z.writestr("manifest.json", json.dumps(manifest))
        z.writestr("outputs.jsonl", "".join(json.dumps(r) + "\n" for r in records))
    return path


def test_load_bundle(tmp_path):
    manifest, data, memory, digest = mb.load_bundle(write_bundle(tmp_path/"memory_corpus.zip"))
    assert manifest["family"] == "llama" and len(digest) == 64
    assert [r["id"] for r in data["corpus"]] == manifest["seed_ids"]
    assert data["eos"] == [9] and data["excluded_ids"] == ["math500:99"]
    assert [d["id"] for d in memory] == ["gsm8k_train:1", "gsm8k_train:2", "gsm8k_train:3"]   # empty output dropped
    assert isinstance(E.seed_bank(F.Index, data), F.Index)
    assert mb.load_bundle(tmp_path)[3] == digest                                            # folder form
    for bad in (dict(finished=False), dict(smoke=True), dict(drop="gsm8k_train:2")):
        with pytest.raises(ValueError):
            mb.load_bundle(write_bundle(tmp_path/"bad.zip", **bad))
    with pytest.raises(ValueError):
        E.seed_bank(F.Index, data, ("humaneval", "mbpp"))


# ---- Llama pair ---------------------------------------------------------------------------------------------

def test_method_arms_are_lossless_with_a_llama_pair():
    q, p = llama(7), llama(3)
    ids = [5, 8, 6, 9, 5, 8, 6, 9]
    E.register_memory_arms()
    with torch.inference_mode():
        gold = decode_ar(p, ids, {47}, 24)["token_ids"]
        infer = E.make_infer(q, p, {47}, 24, E.RunState(), measure=False)
        for arm in E.GEN_ARMS:
            F.HANDOFF.clear()
            corpus = F.Index()
            corpus.append([], gold * 3 + ids)
            assert infer(ids, corpus, arm)["tokens"] == gold, arm


def test_target_map_accepts_llama(tmp_path, monkeypatch):
    import suffix_lab.runtime as R
    cfg = LlamaConfig(vocab_size=48, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
                      num_attention_heads=4, num_key_value_heads=2)
    cfg.save_pretrained(tmp_path)
    seen = {}
    monkeypatch.setattr(R, "load_model", lambda path, device, precision, attention, device_map: (
        seen.update(device_map) or SimpleNamespace()))
    R.load_target(str(tmp_path), dict(target_precision="fp16", target_gpu0_layers=3))
    assert seen["model.layers.2"] == 0 and seen["model.layers.3"] == 1 and seen["lm_head"] == 1
    with pytest.raises(ValueError):
        R.load_target(str(tmp_path), dict(target_precision="fp16", target_gpu0_layers=4))


# ---- retrieval baselines with memory ------------------------------------------------------------------------

@pytest.mark.skipif(not (shutil.which("cmake") and shutil.which("ninja")), reason="needs cmake/ninja")
def test_related_mem_arms_are_lossless_and_memory_reaches_the_baselines():
    from related_baselines import RestDatastore, RestProposer
    q, p = llama(7), llama(3)
    prompts = ([5, 8, 6, 9, 5, 8, 6, 9], [6, 9, 5, 8, 6, 9, 5, 8])
    with torch.inference_mode():
        golds = [decode_ar(p, ids, {47}, 32)["token_ids"] for ids in prompts]
    memory = [g + g for g in golds]
    with TemporaryDirectory() as tmp:
        state = E.build_state("related_mem", p, None, [[5, 8, 6, 9, 1, 2]], Path(tmp), memory)
        rest = RestProposer(RestDatastore([5, 8, 6, 9, 1, 2, 3] * 4), fallback=1)
        rest_mem = RestProposer(RestDatastore([5, 8, 6, 9, 1, 2, 3] * 4 + memory[0] + memory[1]), fallback=1)
        infer = E.make_infer(q, p, {47}, 32, state, rest, measure=False, rest_mem=rest_mem)
        E.register_memory_arms()
        with torch.inference_mode():
            p_calls = {}
            for ids, gold in zip(prompts, golds):
                for arm in E.RELATED_MEM_ARMS:
                    F.HANDOFF.clear()
                    corpus = F.Index()
                    corpus.append([], ids)
                    result = infer(ids, corpus, arm)
                    assert result["tokens"] == gold, arm
                    p_calls[arm] = p_calls.get(arm, 0) + result["counts"]["rounds"]
        assert p_calls["suffix_decoding+mem_all"] < p_calls["suffix_decoding"]
        assert p_calls["rest+mem_all"] < p_calls["rest"]
        assert len(state.suffix.history) == len(state.suffix_mem.history) == 2
        dumped = pickle.loads(pickle.dumps(state.dump()))
        again = E.build_state("related_mem", p, None, [[5, 8, 6, 9, 1, 2]], Path(tmp), memory)
        again.load(dumped)
        ctx = prompts[0] + golds[0][:3]
        for a, b in ((state.suffix_mem, again.suffix_mem), (state.suffix, again.suffix)):
            a.start(prompts[0])
            b.start(prompts[0])
            assert a.propose(ctx, 16) == b.propose(ctx, 16)


def test_p_only_arms_keep_the_seed_bank():
    assert {"suffix_decoding", "rest"} <= set(E.P_ONLY)
    assert all(mb.memory_base(a)[0] in E.P_ONLY for a in ("suffix_decoding+mem_all", "rest+mem_all"))


# ---- report -------------------------------------------------------------------------------------------------

def test_report_judges_the_new_suites(tmp_path, monkeypatch):
    import memory_e2e_report as R
    rows = []
    for i in range(20):
        d = ("humaneval", "mbpp")[i % 2]
        runs = {}
        for arm, wall, q in (("target_ar", 300, 0), ("fixed2_stop", 100, 40), ("fixed2_stop+mem_all", 92, 34),
                             ("fixed2_stop+mem_sim64", 95, 36)):
            runs[arm] = dict(tokens=[1] * 10, counts=dict(wall_ms=wall - (2 if d == "mbpp" and "mem" in arm else 0),
                                                          draft_forwards=q, rounds=5))
        rows.append(dict(dataset=d, prompt=f"{d}:{i}", runs=runs, exact={a: True for a in runs}))
    stats = {a: R.arm_stats(rows, a) for a in rows[0]["runs"]}
    held = {c["id"]: c["held"] for c in R.predictions_gen(rows, stats, "memory_code")}
    assert held == {"P13": True, "P14": True, "P15": True}
    held = {c["id"]: c["held"] for c in R.predictions_gen(rows, stats, "memory_llama")}
    assert held["P9"] and held["P11"] and held["P12"]


# ---- Kaggle stage queue -------------------------------------------------------------------------------------

def test_stage_expansion_and_resume_lookup(tmp_path):
    assert K.expand("A,B") == list(K.ORDER[:4])
    assert K.expand("C") == ["related_mem"]
    assert K.expand("code_memory") == ["code_corpus", "code_memory"]
    with pytest.raises(ValueError):
        K.expand("D")
    old = tmp_path/"old"/"pipeline"/"llama_corpus"
    old.mkdir(parents=True)
    assert K.find_prior(tmp_path/"old", "llama_corpus") == old
    assert K.find_prior(tmp_path/"old", "code_corpus") is None
    assert K.find_prior(None, "llama_corpus") is None
    assert not K.done("llama_corpus", old)
    bundle = write_bundle(old/"memory_corpus.zip")
    assert K.done("llama_corpus", old) and K.only(old, "memory_corpus.zip") == bundle


def test_code_runs_before_llama_and_access_is_polled():
    assert K.expand("A,B") == ["code_corpus", "code_memory", "llama_corpus", "llama_memory"]
    answers = iter([False, True, True, True])
    naps = []
    assert K.wait_for_access("t", lambda: 5.0, sleep=naps.append, check=lambda repo, token: next(answers))
    assert naps == [K.POLL_SECONDS]
    assert not K.wait_for_access("t", lambda: 1.0, sleep=naps.append, check=lambda repo, token: False)
    assert naps == [K.POLL_SECONDS]
    now = [0.0]
    naps = []

    def nap(seconds):
        naps.append(seconds)
        now[0] += seconds
    assert not K.wait_for_access("t", lambda: 10.0, sleep=nap, check=lambda repo, token: False, max_wait=1.0,
                                 clock=lambda: now[0])
    assert len(naps) == 6                       # one hour waited; one more poll would pass it


def test_can_read_maps_http_answers():
    from urllib.error import HTTPError

    class Ok:
        status = 200
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False

    def refuse(request, timeout):
        assert request.get_header("Authorization") == "Bearer secret" and request.get_method() == "HEAD"
        raise HTTPError(request.full_url, 403, "gated", None, None)
    assert K.can_read("meta-llama/x", "secret", opener=lambda request, timeout: Ok())
    assert not K.can_read("meta-llama/x", "secret", opener=refuse)


def test_eval_command_points_at_the_bundle(tmp_path):
    root = tmp_path/"work"
    write_bundle((K.stage_dir(root, "llama_corpus")/"x").mkdir(parents=True) or
                 K.stage_dir(root, "llama_corpus")/"x"/"memory_corpus.zip")
    args = SimpleNamespace(hours=11.0, started=__import__("time").perf_counter(), revision="a" * 40, input="/in")
    cmd = K.command_for("llama_memory", args, root, None, ROOT/"scripts")
    assert cmd[cmd.index("--suite") + 1] == "memory_llama"
    assert cmd[cmd.index("--bundle") + 1].endswith("memory_corpus.zip")
    corpus = K.command_for("llama_corpus", args, root, None, ROOT/"scripts")
    assert corpus[corpus.index("--family") + 1] == "llama" and "--seed-input" in corpus
    code = K.command_for("code_corpus", args, root, None, ROOT/"scripts")
    assert "--seed-input" not in code
    with pytest.raises(RuntimeError):
        K.command_for("code_memory", args, root, None, ROOT/"scripts")
