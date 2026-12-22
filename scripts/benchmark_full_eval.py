"""Full paired evaluation on 100 new MATH-500 + 100 new GSM8K prompts (Kaggle T4 x2, greedy, fp16).

One run measures, on the same prompts and the same session:
  * reference and outside baselines: target-only greedy P, vanilla AR-AR speculative decoding (Q drafts
    16 tokens, no retrieval), Ouroboros gamma=4 with the phrase pool reset per prompt and kept across
    prompts (history reuse);
  * the retrieval-tree family: W32 + Soft Backoff and fuse_only;
  * stop rules on fuse_only: fixed draft length 8, a frozen hazard threshold (SpecDec++ form), a
    training-free Q-confidence threshold (prod p_top1, AdaEDL/SpecDec style) and the cost-aware handoff;
  * hedging: fixed2 lanes without a stop, runner-up roots + stop, fixed2 lanes + stop (the clean method),
    fixed2 lanes + confidence stop, and top4_budgeted_stop (previous best real run).
`--suite related` runs, on the same prompts, the related-work baselines that can use this model pair:
HF assisted generation and prompt lookup decoding, SuffixDecoding, Token Recycling, REST and AdaEDL,
with target-only P, W32, fuse_stop and fixed2_stop as anchors (see related_baselines.py).
Every output is compared token by token with target-only P. For each mismatch the P logits at the
first differing position are stored, so near-ties can be told apart from logic errors. Thresholds and
hazard priors were tuned on the 100-prompt trace set, which is disjoint from these prompts."""

import argparse
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import io
import json
from pathlib import Path
import pickle
from random import Random

import numpy as np
import sys
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZipFile

from benchmark_online_corpus import DATA_SHA256, atomic, canonical, load_data
from benchmark_retrieval_tree_100 import first_difference, seed_index
from memory_bank import (MEMORY_CORPUS, MEMORY_CORPUS_SHA256, ClusterBank, SelectBank, cluster_k, common_tokens, load_bundle, load_corpus,
                         random_partition,
                         memory_base, select_k)
from model_families import FAMILIES, WORKLOADS, eval_rows

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT/"configs/full_eval_200.json"
ARCHIVE = "full_eval_results.zip"
REFERENCE = "target_ar"
BASE = "w32_backoff"
SPECIAL = ("target_ar", "vanilla_sd", "ouro4_reset", "ouro4_hist")
FRONTIER = ("w32_backoff", "fuse_only", "fuse_len8", "fuse_static", "fuse_qconf", "fuse_stop",
            "fixed2", "roots_stop", "fixed2_stop", "fixed2_qconf", "top4_budgeted_stop")
ARMS = SPECIAL + FRONTIER
METHOD = "fixed2_stop"
RELATED = ("target_ar", "w32_backoff", "fuse_stop", "fixed2_stop", "fuse_adaedl", "hf_assisted", "hf_pld",
           "suffix_decoding", "token_recycling", "rest")
RELATED_PAIRS = (
    ("fuse_adaedl", "fuse_stop"), ("w32_backoff", "fuse_adaedl"),
    ("hf_assisted", "w32_backoff"), ("hf_pld", "w32_backoff"), ("suffix_decoding", "w32_backoff"),
    ("token_recycling", "w32_backoff"), ("rest", "w32_backoff"),
    ("hf_assisted", "fixed2_stop"), ("hf_pld", "fixed2_stop"), ("suffix_decoding", "fixed2_stop"),
    ("token_recycling", "fixed2_stop"), ("rest", "fixed2_stop"), ("fuse_adaedl", "fixed2_stop"))
PAIRS = (
    ("vanilla_sd", "w32_backoff"), ("ouro4_reset", "ouro4_hist"), ("ouro4_hist", "w32_backoff"),
    ("w32_backoff", "fuse_only"),
    ("fuse_only", "fuse_len8"), ("fuse_only", "fuse_static"), ("fuse_only", "fuse_qconf"),
    ("fuse_only", "fuse_stop"), ("fuse_len8", "fuse_stop"), ("fuse_static", "fuse_stop"),
    ("fuse_qconf", "fuse_stop"),
    ("fuse_only", "fixed2"), ("fixed2", "fixed2_stop"), ("fuse_stop", "roots_stop"),
    ("fuse_stop", "fixed2_stop"), ("roots_stop", "fixed2_stop"), ("fuse_qconf", "fixed2_qconf"),
    ("fixed2_qconf", "fixed2_stop"), ("fixed2_stop", "top4_budgeted_stop"),
    ("ouro4_hist", "fixed2_stop"), ("vanilla_sd", "fixed2_stop"))
# Drafter swap: same target and prompts, drafters with other call costs (same tokenizer as 1.5B).
# The 1.5B drafter runs again on the new prompts as the in-run anchor (pinned in source-lock.json).
DRAFTERS = {"q05": ("Qwen/Qwen2.5-0.5B-Instruct", "cuda:0"), "q15": ("Qwen/Qwen2.5-1.5B-Instruct", "cuda:0"), "q3": ("Qwen/Qwen2.5-3B-Instruct", "cuda:1")}
FULL_BASES = ("w32_backoff", "fuse_only", "fuse_static", "fuse_qconf", "fuse_stop", "fixed2", "fixed2_stop")
DRAFTER_BASES = {"q05": FULL_BASES, "q15": tuple(b for b in FULL_BASES if b != "fuse_qconf"), "q3": FULL_BASES}
DRAFTER_ARMS = ("target_ar",) + tuple(f"{d}:{b}" for d in DRAFTERS for b in DRAFTER_BASES[d])
DRAFTER_PAIRS = tuple((f"{d}:{a}", f"{d}:{b}") for d in DRAFTERS for a, b in (
    ("w32_backoff", "fuse_only"), ("fuse_only", "fuse_stop"), ("fuse_static", "fuse_stop"), ("fuse_qconf", "fuse_stop"),
    ("fuse_only", "fixed2"), ("fuse_stop", "fixed2_stop"), ("w32_backoff", "fixed2_stop"))
    if a in DRAFTER_BASES[d] and b in DRAFTER_BASES[d])
# Memory suite: the method and its stop-only ablation, with the corpus pre-seeded by the pinned memory corpus
# (all GSM8K/MATH outputs) or rebuilt per prompt from the 128 most similar documents. See
# docs/MEMORY_E2E_PREDICTIONS.vi.md for the pre-registered predictions.
MEMORY_ARMS = ("target_ar", "fuse_stop", "fuse_stop+mem_all", "fixed2_stop", "fixed2_stop+mem_all",
               "fixed2_stop+mem_sim128")
MEMORY_PAIRS = (("fuse_stop", "fuse_stop+mem_all"), ("fixed2_stop", "fixed2_stop+mem_all"),
                ("fixed2_stop", "fixed2_stop+mem_sim128"), ("fixed2_stop+mem_sim128", "fixed2_stop+mem_all"),
                ("fuse_stop", "fixed2_stop"))
# Re-run of the bounded-memory arms with the lazy selection bank (memory_bank.LazyIndex), docs/MEMORY_E2E_PREDICTIONS.vi.md.
MEMORY_SEL_ARMS = ("target_ar", "fixed2_stop", "fixed2_stop+mem_all", "fixed2_stop+mem_sim128", "fixed2_stop+mem_sim64")
MEMORY_SEL_PAIRS = (("fixed2_stop", "fixed2_stop+mem_all"), ("fixed2_stop", "fixed2_stop+mem_sim128"),
                    ("fixed2_stop", "fixed2_stop+mem_sim64"), ("fixed2_stop+mem_sim128", "fixed2_stop+mem_all"),
                    ("fixed2_stop+mem_sim64", "fixed2_stop+mem_sim128"))
# Generality checks (docs/MEMORY_E2E_PREDICTIONS.vi.md, P9-P18): the same memory arms with the Llama pair on math
# (memory_llama) and with the Qwen pair on code (memory_code), each reading its corpus bundle made by
# scripts/memory_corpus.py; and the retrieval baselines given the same memory as the method (related_mem).
GEN_ARMS = ("target_ar", "fixed2_stop", "fixed2_stop+mem_all", "fixed2_stop+mem_sim64")
GEN_PAIRS = (("target_ar", "fixed2_stop"), ("fixed2_stop", "fixed2_stop+mem_all"),
             ("fixed2_stop", "fixed2_stop+mem_sim64"), ("fixed2_stop+mem_sim64", "fixed2_stop+mem_all"))
RELATED_MEM_ARMS = ("target_ar", "fixed2_stop", "fixed2_stop+mem_all", "fixed2_stop+mem_sim64",
                    "suffix_decoding", "suffix_decoding+mem_all", "rest", "rest+mem_all")
RELATED_MEM_PAIRS = (("fixed2_stop", "fixed2_stop+mem_all"), ("fixed2_stop", "fixed2_stop+mem_sim64"),
                     ("suffix_decoding", "suffix_decoding+mem_all"), ("rest", "rest+mem_all"),
                     ("suffix_decoding", "fixed2_stop"), ("suffix_decoding+mem_all", "fixed2_stop+mem_all"),
                     ("suffix_decoding+mem_all", "fixed2_stop+mem_sim64"), ("rest+mem_all", "fixed2_stop+mem_sim64"))
# Unsupervised cluster memory (docs/MEMORY_E2E_PREDICTIONS.vi.md, P19-P25): the corpus split once into 2 clusters
# of its prompts (TF-IDF + k-means, no labels), one prebuilt index per cluster, a prompt routed to its nearest
# cluster; run on the three settings so far (Qwen math, Llama math, Qwen code) beside mem_all and mem_sim64.
CLUSTER_ARMS = ("target_ar", "fixed2_stop", "fixed2_stop+mem_all", "fixed2_stop+mem_sim64", "fixed2_stop+mem_cluster2")
CLUSTER_PAIRS = (("target_ar", "fixed2_stop"), ("fixed2_stop", "fixed2_stop+mem_all"),
                 ("fixed2_stop", "fixed2_stop+mem_sim64"), ("fixed2_stop", "fixed2_stop+mem_cluster2"),
                 ("fixed2_stop+mem_all", "fixed2_stop+mem_cluster2"),
                 ("fixed2_stop+mem_sim64", "fixed2_stop+mem_cluster2"))
CLUSTER_SUITES = ("cluster_qwen", "cluster_llama", "cluster_code")
# Placement suite (docs/MEMORY_E2E_PREDICTIONS.vi.md, P26-P33), Qwen math on the Main prompts, one session: memory
# appended to the draft (Ouroboros gamma 4 and 16, phrase pools kept across prompts) against memory inside the
# drafter's check (fuse_only and fixed2_stop), the 2x2 memory x stop rule (fuse_only / fuse_stop, with and without the
# full corpus) and the width check (fixed2_stop with 64 nodes per Q forward). Rounds of the stop arms log the hazard
# features of every drafted token, and every prompt logs Q's top-8 log-probabilities along P's greedy output (one
# forward after the timed arms), so stop decisions can be replayed offline.
PLACEMENT_ARMS = ("target_ar", "ouro4_hist", "ouro16_hist", "fuse_only", "fuse_only+mem_all", "fuse_stop",
                  "fuse_stop+mem_all", "fixed2_stop", "fixed2_stop_w64")
PLACEMENT_PAIRS = (("ouro4_hist", "fixed2_stop"), ("ouro16_hist", "fixed2_stop"), ("ouro4_hist", "fuse_only"),
                   ("ouro16_hist", "fuse_only"), ("fuse_only", "fuse_only+mem_all"), ("fuse_stop", "fuse_stop+mem_all"),
                   ("fuse_only", "fuse_stop"), ("fuse_only+mem_all", "fuse_stop+mem_all"),
                   ("fuse_stop", "fixed2_stop"), ("fixed2_stop", "fixed2_stop_w64"))
Q_TOP = 8
# Review round 2 (docs/MEMORY_E2E_PREDICTIONS.vi.md, P34-P42), two Kaggle notebooks that can run at the same time.
# staged: Staged-SD-style drafting (a chain checked by Q, the corpus as a static store) against the in-drafter tree
# with all sources, split into its two factors (chain vs tree, static store vs all sources); the full method; the
# candidate-competition intervention on the GPU (3 fake candidates per lookup); Ouroboros with and without the corpus.
STAGED_ARMS = ("target_ar", "chain_store+mem_frozen", "chain+mem_all", "fuse_store+mem_frozen", "fuse_only+mem_all",
               "fixed2_stop+mem_all", "fuse_fake+mem_all", "ouro4_hist", "ouro4_hist+mem_all")
STAGED_PAIRS = (("chain_store+mem_frozen", "fuse_only+mem_all"), ("chain_store+mem_frozen", "fuse_store+mem_frozen"),
                ("chain_store+mem_frozen", "chain+mem_all"), ("fuse_store+mem_frozen", "fuse_only+mem_all"),
                ("chain+mem_all", "fuse_only+mem_all"), ("chain_store+mem_frozen", "fixed2_stop+mem_all"),
                ("fuse_only+mem_all", "fixed2_stop+mem_all"), ("fuse_only+mem_all", "fuse_fake+mem_all"),
                ("ouro4_hist", "ouro4_hist+mem_all"), ("ouro4_hist+mem_all", "fixed2_stop+mem_all"))
STAGED_LLAMA_ARMS = ("target_ar", "chain_store+mem_frozen", "fuse_store+mem_frozen", "fuse_only+mem_all",
                     "fixed2_stop+mem_all")
STAGED_LLAMA_PAIRS = tuple((a, b) for a, b in STAGED_PAIRS if a in STAGED_LLAMA_ARMS and b in STAGED_LLAMA_ARMS)
# long: the first 50 + 50 Main prompts with up to 512 new tokens (most Main outputs were cut at 256).
LONG_ARMS = ("target_ar", "fixed2_stop", "fixed2_stop+mem_all")
LONG_PAIRS = (("target_ar", "fixed2_stop"), ("fixed2_stop", "fixed2_stop+mem_all"))
# holdout_mixed: 300 new prompts (math and code interleaved in one stream), memory = math corpus + code corpus;
# all of it, two unsupervised clusters, or a random partition with the same cluster sizes and the same routing.
HOLDOUT_ARMS = ("target_ar", "fixed2_stop", "fixed2_stop+mem_all", "fixed2_stop+mem_cluster2", "fixed2_stop+mem_rand2")
HOLDOUT_PAIRS = (("fixed2_stop", "fixed2_stop+mem_all"), ("fixed2_stop+mem_all", "fixed2_stop+mem_cluster2"),
                 ("fixed2_stop+mem_rand2", "fixed2_stop+mem_cluster2"), ("fixed2_stop", "fixed2_stop+mem_cluster2"))
HOLDOUT_CONFIG = ROOT/"configs/holdout_mixed_300.json"
HOLDOUT_DOMAINS = ("math500", "gsm8k", "humaneval", "mbpp")
# fp32_small: Qwen2.5-0.5B drafts for Qwen2.5-1.5B, once in FP32 and once in FP16 (prefix fp16:), 50 + 50 Main
# prompts: does the in-drafter memory leave drafts and outputs unchanged when arithmetic is exact enough?
FP32_ARMS = ("target_ar", "fuse_only", "fuse_only+mem_all", "fp16:target_ar", "fp16:fuse_only",
             "fp16:fuse_only+mem_all")
FP32_PAIRS = (("fuse_only", "fuse_only+mem_all"), ("fp16:fuse_only", "fp16:fuse_only+mem_all"),
              ("fp16:target_ar", "target_ar"))
FP32_MODELS = ("Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct")
# eagle_ref (task 5): our method on the Llama pair, the same session and prompts as the EAGLE-3 run that follows it
# (scripts/eagle3_t4.py reads its prompts from this suite's results ZIP).
EAGLE_REF_ARMS = ("target_ar", "fixed2_stop", "fixed2_stop+mem_all")
EAGLE_REF_PAIRS = (("target_ar", "fixed2_stop"), ("target_ar", "fixed2_stop+mem_all"),
                   ("fixed2_stop", "fixed2_stop+mem_all"))
REVIEW2_SUITES = ("staged", "staged_llama", "long", "holdout_mixed", "fp32_small", "eagle_ref")
# Round 3 (docs/MEMORY_E2E_PREDICTIONS.vi.md, P58-P64): the main table, one session per setting, every baseline beside
# the method, its memory and its self-calibrating ranking; and the memory sources left out one at a time on GPU.
# Llama drops Ouroboros (its adapter is written for Qwen); code drops REST (its datastore is GSM8K + MATH train).
TABLE_ARMS = ("target_ar", "hf_assisted", "hf_pld", "rest", "suffix_decoding", "token_recycling", "ouro4_hist",
              "chain_store+mem_frozen", "fixed2_stop", "fixed2_stop+mem_all", "fixed2_rank+mem_all")
TABLE_LLAMA_ARMS = tuple(a for a in TABLE_ARMS if a != "ouro4_hist")
TABLE_CODE_ARMS = tuple(a for a in TABLE_ARMS if a != "rest")
TABLE_COMPARE = ("hf_assisted", "hf_pld", "rest", "suffix_decoding", "token_recycling", "ouro4_hist",
                 "chain_store+mem_frozen", "fixed2_stop")


def table_pairs(arms):
    return (tuple(("target_ar", a) for a in arms[1:]) + tuple((a, "fixed2_stop+mem_all") for a in TABLE_COMPARE if a in arms)
            + (("fixed2_stop+mem_all", "fixed2_rank+mem_all"),))


LOO_ARMS = ("fixed2_stop+mem_all", "fixed2_noH+mem_all", "fixed2_stop", "fixed2_stop+mem_frozen", "fixed2_noR+mem_all")
LOO_PAIRS = tuple((a, "fixed2_stop+mem_all") for a in LOO_ARMS[1:])
TABLE_SUITES = ("table_qwen", "table_llama", "table_code")
ROUND3_SUITES = TABLE_SUITES + ("loo_qwen",)
# Follow-up to the 17/12 review (docs/MEMORY_E2E_PREDICTIONS.vi.md, P65-P68): decoys at weight 0 / half / full on the
# GPU, the full Llama 2x2 (chain vs tree x static store vs all sources), the memory gain over three independently
# reset prompt orders, and generation up to 1,024 tokens.
DECOY_ARMS = ("fuse_only+mem_all", "fuse_fake0+mem_all", "fuse_fakeh+mem_all", "fuse_fake+mem_all")
DECOY_PAIRS = tuple(("fuse_only+mem_all", a) for a in DECOY_ARMS[1:])
GRID_LLAMA_ARMS = ("chain_store+mem_frozen", "fuse_store+mem_frozen", "chain+mem_all", "fuse_only+mem_all")
GRID_LLAMA_PAIRS = (("chain_store+mem_frozen", "fuse_store+mem_frozen"), ("chain_store+mem_frozen", "chain+mem_all"),
                    ("fuse_store+mem_frozen", "fuse_only+mem_all"), ("chain+mem_all", "fuse_only+mem_all"),
                    ("chain_store+mem_frozen", "fuse_only+mem_all"))
ORDER_ARMS = ("fixed2_stop", "fixed2_stop+mem_all")
ORDER_PAIRS = (("fixed2_stop", "fixed2_stop+mem_all"),)
ORDER_SEEDS = {"order_s1": 101, "order_s2": 202, "order_s3": 303}
EOS_ARMS = ("target_ar", "fixed2_stop+mem_all")
EOS_PAIRS = (("target_ar", "fixed2_stop+mem_all"),)
# Extension 1 (P87-P90): the cost rule with frozen cost terms beside the adaptive one, with and without memory; the
# same session is then replayed without P (--replay-of) from Q and the output text.
M5_ARMS = ("target_ar", "fixed2_stop", "fixed2_stop+mem_all", "fixed2_fcost", "fixed2_fcost+mem_all")
M5_PAIRS = (("target_ar", "fixed2_stop"), ("target_ar", "fixed2_fcost"), ("fixed2_stop", "fixed2_fcost"),
            ("fixed2_stop", "fixed2_stop+mem_all"), ("fixed2_fcost", "fixed2_fcost+mem_all"),
            ("fixed2_stop+mem_all", "fixed2_fcost+mem_all"))
REPLAY_ARMS = ("fixed2_fcost", "fixed2_fcost+mem_all", "fixed2_stop", "fixed2_stop+mem_all")
# M6 (P91-P99): the same five arms on Llama 1B -> 8B math and on Qwen code, each with its own corpus bundle.
M5_SUITES = ("m5_qwen", "m5_llama", "m5_code")
FOLLOWUP_SUITES = ("decoy_qwen", "grid_llama", "eos_qwen") + tuple(ORDER_SEEDS) + M5_SUITES
BALANCED_SUITES = REVIEW2_SUITES + ROUND3_SUITES + FOLLOWUP_SUITES
# Methods that draft without Q; their banks stay the 16 seeds (as in the related suite) whatever their memory.
P_ONLY = ("hf_assisted", "hf_pld", "suffix_decoding", "token_recycling", "rest")
OURO = ("ouro4_reset", "ouro4_hist", "ouro16_hist", "ouro4_hist+mem_all")
MEMORY_SUITES = (("memory", "memory_sel", "memory_llama", "memory_code", "related_mem") + CLUSTER_SUITES + ("placement",)
                 + REVIEW2_SUITES + ROUND3_SUITES + FOLLOWUP_SUITES)
BUNDLE_SUITES = ("memory_llama", "memory_code", "cluster_llama", "cluster_code", "staged_llama", "holdout_mixed",
                 "eagle_ref", "table_llama", "table_code", "grid_llama", "m5_llama", "m5_code")
SUITE_FAMILY = {"memory_llama": "llama", "cluster_llama": "llama", "staged_llama": "llama", "eagle_ref": "llama",
                "table_llama": "llama", "grid_llama": "llama", "m5_llama": "llama"}
SUITE_WORKLOAD = {"memory_code": "code", "cluster_code": "code", "holdout_mixed": "mixed", "table_code": "code",
                  "m5_code": "code"}
# Bundle workload each bundle suite reads (the mixed holdout reads the code bundle; its math half is the pinned data).
BUNDLE_WORKLOAD = {"holdout_mixed": "code"}
CODE_CONFIG = ROOT/WORKLOADS["code"]["config"]
DRAFTER_CONFIG = ROOT/"configs/drafter_swap_100.json"
DRAFTER_SUITES = ("drafter", "drafter-main")
SUITES = {"main": (ARMS, PAIRS), "related": (RELATED, RELATED_PAIRS), "memory": (MEMORY_ARMS, MEMORY_PAIRS),
          "memory_sel": (MEMORY_SEL_ARMS, MEMORY_SEL_PAIRS), "memory_llama": (GEN_ARMS, GEN_PAIRS),
          "memory_code": (GEN_ARMS, GEN_PAIRS), "related_mem": (RELATED_MEM_ARMS, RELATED_MEM_PAIRS),
          **{suite: (DRAFTER_ARMS, DRAFTER_PAIRS) for suite in DRAFTER_SUITES},
          **{suite: (CLUSTER_ARMS, CLUSTER_PAIRS) for suite in CLUSTER_SUITES},
          "placement": (PLACEMENT_ARMS, PLACEMENT_PAIRS), "staged": (STAGED_ARMS, STAGED_PAIRS),
          "staged_llama": (STAGED_LLAMA_ARMS, STAGED_LLAMA_PAIRS), "long": (LONG_ARMS, LONG_PAIRS),
          "holdout_mixed": (HOLDOUT_ARMS, HOLDOUT_PAIRS), "fp32_small": (FP32_ARMS, FP32_PAIRS),
          "eagle_ref": (EAGLE_REF_ARMS, EAGLE_REF_PAIRS),
          "table_qwen": (TABLE_ARMS, table_pairs(TABLE_ARMS)), "table_llama": (TABLE_LLAMA_ARMS, table_pairs(TABLE_LLAMA_ARMS)),
          "table_code": (TABLE_CODE_ARMS, table_pairs(TABLE_CODE_ARMS)), "loo_qwen": (LOO_ARMS, LOO_PAIRS),
          "decoy_qwen": (DECOY_ARMS, DECOY_PAIRS), "grid_llama": (GRID_LLAMA_ARMS, GRID_LLAMA_PAIRS),
          "eos_qwen": (EOS_ARMS, EOS_PAIRS), **{s: (ORDER_ARMS, ORDER_PAIRS) for s in ORDER_SEEDS},
          **{s: (M5_ARMS, M5_PAIRS) for s in M5_SUITES}}
SUITE_CONFIG = {"main": CONFIG, "related": CONFIG, "memory": CONFIG, "memory_sel": CONFIG, "drafter": DRAFTER_CONFIG,
                "drafter-main": CONFIG, "memory_llama": CONFIG, "memory_code": CODE_CONFIG, "related_mem": CONFIG,
                "cluster_qwen": CONFIG, "cluster_llama": CONFIG, "cluster_code": CODE_CONFIG, "placement": CONFIG,
                "staged": CONFIG, "staged_llama": CONFIG, "long": CONFIG, "fp32_small": CONFIG,
                "holdout_mixed": HOLDOUT_CONFIG, "eagle_ref": CONFIG, "table_qwen": CONFIG, "table_llama": CONFIG,
                "table_code": CODE_CONFIG, "loo_qwen": CONFIG, **dict.fromkeys(FOLLOWUP_SUITES, CONFIG),
                "m5_code": CODE_CONFIG}
PROMPTS_PER_DOMAIN = {"main": 100, "related": 100, "memory": 100, "memory_sel": 100, "drafter": 50, "drafter-main": 100,
                      "memory_llama": 100, "memory_code": 100, "related_mem": 100,
                      **dict.fromkeys(CLUSTER_SUITES, 100), "placement": 100, "staged": 100, "staged_llama": 100,
                      "long": 50, "fp32_small": 50, "holdout_mixed": None, "eagle_ref": 100,
                      **dict.fromkeys(ROUND3_SUITES, 100), **dict.fromkeys(FOLLOWUP_SUITES, 100), "eos_qwen": 50}
# Drafter suite: 0.5B + 1.5B share cuda:0 and 3B sits on cuda:1, so only 16 target layers go to cuda:0
# (about 12.7 GB of weights per GPU; the main run's peak extra memory was under 0.11 GB).
GPU0_LAYERS = {"main": 18, "related": 18, "memory": 18, "memory_sel": 18, **dict.fromkeys(DRAFTER_SUITES, 16),
               "memory_llama": FAMILIES["llama"]["eval_gpu0_layers"], "memory_code": 18, "related_mem": 18,
               "cluster_qwen": 18, "cluster_llama": FAMILIES["llama"]["eval_gpu0_layers"], "cluster_code": 18,
               "placement": 18, "staged": 18, "staged_llama": FAMILIES["llama"]["eval_gpu0_layers"], "long": 18,
               "holdout_mixed": 18, "eagle_ref": FAMILIES["llama"]["eval_gpu0_layers"], "table_qwen": 18,
               "table_llama": FAMILIES["llama"]["eval_gpu0_layers"], "table_code": 18, "loo_qwen": 18,
               **dict.fromkeys(FOLLOWUP_SUITES, 18), "grid_llama": FAMILIES["llama"]["eval_gpu0_layers"],
               "m5_llama": FAMILIES["llama"]["eval_gpu0_layers"]}


def suite_family(suite):
    return SUITE_FAMILY.get(suite, "qwen")


def suite_workload(suite):
    return SUITE_WORKLOAD.get(suite, "math")


def drafter_of(arm):
    """'q05:fuse_stop' -> ('q05', 'fuse_stop'); arms without a prefix use the default 1.5B drafter."""
    return tuple(arm.split(":", 1)) if ":" in arm else (None, arm)


def register_drafter_arms():
    """Give every drafter-prefixed arm its own entry (and so its own handoff state) in the core."""
    from frontier_e2e_core import ARMS as CORE, BASE as CORE_BASE
    for d in DRAFTERS:
        for b in DRAFTER_BASES[d]:
            if b != CORE_BASE:
                CORE.setdefault(f"{d}:{b}", CORE[b])


def register_memory_arms():
    """Give every memory arm its own core entry (and so its own stop/handoff state), same settings as its base."""
    from frontier_e2e_core import ARMS as CORE
    for arm in {a for suite in MEMORY_SUITES for a in SUITES[suite][0]}:
        base, mode = memory_base(arm)
        if mode and base in CORE:
            CORE.setdefault(arm, CORE[base])


def settings_name(arm):
    return memory_base(drafter_of(arm)[1])[0]


def remember(bank, prompt, tokens):
    if getattr(bank, "frozen", False):      # a static store (mem_frozen): the arm's own outputs never join it
        return
    if hasattr(bank, "add_output"):
        bank.add_output(prompt, tokens)
    else:
        bank.append([], tokens)


STATE = "persistent_state.pkl"
REST_SETUP = "rest_setup.json"
COLUMNS = ("wall_ms", "prefill_ms", "draft_ms", "verify_ms", "maintenance_ms", "q_build_ms", "feedback_ms",
           "index_update_ms", "draft_forwards", "q_fill_calls", "rounds", "accepted", "main_accepted",
           "branch_accepted", "tree_nodes", "shadow_nodes", "q_candidate_nodes", "draft_tokens",
           "handoff_early", "verifier_branch_nodes", "p_branch_wins", "p_branch_extra_committed",
           "reused_shadow_kv", "draft_query_tokens", "draft_phrase_nodes", "accept_phrase", "memory_select_ms",
           "verify_query_tokens", "peak_extra_gpu0_bytes", "peak_extra_gpu1_bytes")


class RunState:
    """Cross-prompt state of the methods that keep one: Ouroboros history pool, Token Recycling matrix,
    SuffixDecoding global tree (rebuilt by replaying earlier responses). Saved after every prompt."""

    def __init__(self, ouro=None, recycling=None, suffix=None, suffix_mem=None, ouro16=None, ouro_mem=None,
                 rankers=None):
        self.ouro, self.recycling, self.suffix, self.suffix_mem = ouro, recycling, suffix, suffix_mem
        self.ouro16, self.ouro_mem = ouro16, ouro_mem
        self.rankers = rankers      # frontier_e2e_core.RANKERS: self-calibrating rankers, learned across prompts

    def dump(self):
        out = {}
        if self.ouro is not None:
            out["ouro"] = self.ouro.token_map
        if self.ouro16 is not None:
            out["ouro16"] = self.ouro16.token_map
        if self.ouro_mem is not None:
            out["ouro_mem"] = self.ouro_mem.token_map
        if self.recycling is not None:
            rows = np.flatnonzero(self.recycling.adj.any(1))
            out["recycling"] = (rows, self.recycling.adj[rows])
        if self.suffix is not None:
            out["suffix"] = list(self.suffix.history)
        if self.suffix_mem is not None:
            out["suffix_mem"] = list(self.suffix_mem.history)
        if self.rankers:
            out["rankers"] = {arm: r.state() for arm, r in self.rankers.items()}
        return out

    def load(self, state):
        if self.ouro is not None:
            self.ouro.token_map = state["ouro"]
        if self.ouro16 is not None:
            self.ouro16.token_map = state["ouro16"]
        if self.ouro_mem is not None:
            self.ouro_mem.token_map = state["ouro_mem"]
        if self.recycling is not None:
            rows, values = state["recycling"]
            self.recycling.adj[rows] = values
        if self.suffix is not None:
            self.suffix.replay(state["suffix"])
        if self.suffix_mem is not None:
            self.suffix_mem.replay(state["suffix_mem"])
        if self.rankers is not None and state.get("rankers"):
            from rank_calibration import BucketCalibrator
            self.rankers.clear()
            self.rankers.update({arm: BucketCalibrator().load(s) for arm, s in state["rankers"].items()})


def williams(n):
    """Williams design: rows of a Latin square in which every arm runs right after every other arm equally often
    (n rows for even n, 2n for odd n), so neither slot nor the arm run just before favours any arm."""
    first, low, high = [0], 1, n - 1
    while len(first) < n:
        first.append(low)
        low += 1
        if len(first) < n:
            first.append(high)
            high -= 1
    rows = [[(x + r) % n for x in first] for r in range(n)]
    return rows if n % 2 == 0 else rows + [row[::-1] for row in rows]


def arm_order(index, arms=ARMS, balanced=False):
    """Fixed shuffled order rotated by prompt position, so every arm runs in every slot equally often. With
    `balanced`, rows of a Williams design instead, which also balance the arm run just before (review suites)."""
    arms = list(arms)
    Random("full-eval-200-v1").shuffle(arms)
    if balanced:
        rows = williams(len(arms))
        return [arms[j] for j in rows[index % len(rows)]]
    rotation = index % len(arms)
    return arms[rotation:] + arms[:rotation]


def plan_mixed(tokenizer, datasets, excluded, config_path=HOLDOUT_CONFIG):
    """The holdout stream: prompts in the config's interleaved order, each domain checked against its pinned size."""
    config = json.loads(config_path.read_text())
    texts = {}
    for domain in HOLDOUT_DOMAINS:
        texts[domain] = eval_rows(domain, datasets)
        if len(texts[domain]) != config["dataset_sizes"][domain]:
            raise ValueError(f"{domain}: dataset size changed")
    order = config["order"]
    if sorted(order) != sorted(f"{d}:{i}" for d in HOLDOUT_DOMAINS for i in config[d]) or len(set(order)) != len(order):
        raise ValueError("Holdout order does not match its per-domain indices")
    prompts = []
    for pid in order:
        domain, i = pid.split(":")
        if pid in excluded or int(i) in set(config["historical"][domain]):
            raise ValueError(f"Holdout prompt was used before: {pid}")
        tokens = tokenizer.apply_chat_template([{"role": "user", "content": texts[domain][int(i)]}], tokenize=True,
                                               add_generation_prompt=True)
        prompts.append(dict(id=pid, dataset=domain, prompt_tokens=tokens))
    return prompts


def plan(tokenizer, datasets, excluded, config_path=CONFIG, domains=WORKLOADS["math"]["domains"], per_domain=None):
    """`per_domain` keeps the first n prompts of each domain (the config's IDs are a random sample)."""
    config = json.loads(config_path.read_text())
    groups = []
    for domain in domains:
        texts = eval_rows(domain, datasets)
        ids = config[domain]
        if not ids or len(set(ids)) != len(ids) or set(ids) & set(config["historical"][domain]):
            raise ValueError(f"{domain}: expected distinct never-used IDs")
        if len(texts) != config["dataset_sizes"][domain]:
            raise ValueError(f"{domain}: dataset size changed")
        group = []
        for i in ids[:per_domain]:
            question = texts[i]
            tokens = tokenizer.apply_chat_template([{"role": "user", "content": question}], tokenize=True,
                                                   add_generation_prompt=True)
            pid = f"{domain}:{i}"
            if pid in excluded:
                raise ValueError(f"Prompt overlaps the seed corpus or an earlier prompt set: {pid}")
            group.append(dict(id=pid, dataset=domain, prompt_tokens=tokens))
        groups.append(group)
    return [r for pair in zip(*groups, strict=True) for r in pair]


def p_choice(p, prompt, reference, other, position):
    """P logits at the first position where `other` leaves the target-only output."""
    import torch

    ids = torch.tensor([list(prompt) + list(reference[:position])], device=p.device)
    logits = p(ids, use_cache=False, logits_to_keep=1).logits[0, -1].float()
    top = logits.topk(5)
    ref, alt = reference[position], other[position]
    return dict(position=position, reference_token=ref, other_token=alt,
                top1=int(top.indices[0]), top2=int(top.indices[1]),
                top1_minus_top2=float(top.values[0] - top.values[1]),
                reference_minus_other=float(logits[ref] - logits[alt]),
                other_rank=int((logits > logits[alt]).sum()))


def q_top(q, prompt, reference, k=Q_TOP):
    """Q's top-k token ids and log-probabilities at every position of P's greedy output (teacher forcing on
    prompt + output, one untimed forward): position t holds Q's choice for reference[t] given reference[:t]."""
    import torch

    if not reference:
        return dict(ids=[], logprobs=[])
    ids = torch.tensor([list(prompt) + list(reference[:-1])], device=q.device)
    logits = q(ids, use_cache=False).logits[0, len(prompt) - 1:].float()
    values, top = logits.topk(k, dim=-1)
    logprobs = values - logits.logsumexp(dim=-1, keepdim=True)
    return dict(ids=top.tolist(), logprobs=[[round(v, 3) for v in row] for row in logprobs.tolist()])


def reference_arm(arms, reference=REFERENCE):
    """The arm whose output the others are compared with: target_ar when the suite runs it, else the suite's first arm
    (the clean method arm of loo_qwen, decoy_qwen, order_s*, grid_llama). Columns keep the name exact_vs_target."""
    arms = list(arms)
    return reference if reference in arms else arms[0]


def compare_to_reference(rows_runs, prompt, diagnose, reference_name=REFERENCE):
    exact, diff, mismatch = {}, {}, {}
    reference = rows_runs[reference_name]["tokens"]
    for arm, run in rows_runs.items():
        position = first_difference(reference, run["tokens"])
        exact[arm], diff[arm] = position is None, position
        if position is not None and position < min(len(reference), len(run["tokens"])) and diagnose:
            mismatch[arm] = diagnose(prompt, reference, run["tokens"], position)
    return exact, diff, mismatch


def write_results(out, manifest, rows, paired, finished=False):
    groups = {"all": rows}
    groups.update({d: [r for r in rows if r["dataset"] == d] for d in sorted({r["dataset"] for r in rows})})
    summary = dict(completed=len(rows), planned=len(manifest["prompts"]),
                   complete=len(rows) == len(manifest["prompts"]), finished=finished, groups={})
    for name, group in groups.items():
        if not group:
            continue
        arms = {}
        for arm in manifest["arms"]:
            counts, tokens = Counter(), 0
            for row in group:
                run = row["runs"][arm]
                counts.update({k: v for k, v in run["counts"].items()
                               if not k.startswith("peak_") and isinstance(v, (int, float))})
                tokens += len(run["tokens"])
            arms[arm] = dict(output_tokens=tokens, tokens_per_second=1000*tokens/counts["wall_ms"],
                             exact_vs_target=sum(row["exact"][arm] for row in group), counts=counts)
        contrasts = {}
        pairs = SUITES[manifest.get("suite", "main")][1]
        ref = reference_arm(manifest["arms"], manifest.get("reference", REFERENCE))
        bases = [(BASE, a) for a in manifest["arms"] if a not in (BASE, ref)] if BASE in manifest["arms"] else []
        for base, arm in ([(ref, a) for a in manifest["arms"] if a != ref] + bases + list(pairs)):
            same = [r for r in group if r["runs"][base]["tokens"] == r["runs"][arm]["tokens"]]
            contrasts[f"{arm}_vs_{base}"] = dict(all=paired(group, base, arm), exact_only=paired(same, base, arm),
                                                 exact_count=len(same))
        summary["groups"][name] = dict(arms=arms, comparisons=contrasts)
    buf = io.StringIO(newline="")
    import csv
    writer = csv.writer(buf)
    writer.writerow(["position", "prompt", "dataset", "arm", "order", "tokens", "exact_vs_target",
                     "first_difference_vs_target", "p_top1_minus_top2_at_difference", *COLUMNS])
    for row in rows:
        for order, arm in enumerate(row["order"]):
            run, diag = row["runs"][arm], row["mismatch"].get(arm, {})
            writer.writerow([row["position"], row["prompt"], row["dataset"], arm, order, len(run["tokens"]),
                             row["exact"][arm], row["first_difference"][arm], diag.get("top1_minus_top2", ""),
                             *(run["counts"].get(k, 0) for k in COLUMNS)])
    path = out/(ARCHIVE + ".tmp")
    with ZipFile(path, "w", ZIP_DEFLATED, compresslevel=3) as archive:
        archive.writestr("summary.json", json.dumps(summary, indent=2))
        archive.writestr("manifest.json", canonical(manifest))
        archive.writestr("per_prompt.csv", buf.getvalue())
        for extra in ("preflight.json", REST_SETUP, STATE):
            if (out/extra).is_file():
                archive.write(out/extra, extra)
        for row in rows:
            archive.writestr(f'rows/{row["position"]:03d}.json', canonical(row))
    path.replace(out/ARCHIVE)
    return summary


def restore(out, manifest, source):
    with ZipFile(source) as archive:
        if json.load(archive.open("manifest.json")) != manifest:
            raise ValueError("Resume ZIP belongs to a different experiment")
        done = json.load(archive.open("summary.json"))["completed"]
        if not 0 <= done <= len(manifest["prompts"]):
            raise ValueError("Invalid checkpoint progress")
        for i in range(done):
            name = f"rows/{i:03d}.json"
            row = json.load(archive.open(name))
            path = out/name
            if path.exists() and json.loads(path.read_bytes()) != row:
                raise ValueError(f"Resume conflicts with {path}")
            if not path.exists():
                atomic(path, row)
        if STATE in archive.namelist() and not (out/STATE).exists():
            atomic_bytes(out/STATE, archive.read(STATE))


def evaluate(out, manifest, banks, infer, paired, *, handoff=None, state=None, diagnose=None,
             deadline=None, clock=perf_counter, annotate=None):
    """Run or resume all prompts. `state` (RunState) holds cross-prompt method state; it is pickled
    after every prompt together with the position it belongs to and restored on resume. `annotate(prompt, runs)`,
    when given, runs after the timed arms of a prompt and its result is stored in the row as `annotation`."""
    signature = sha256(canonical(manifest)).hexdigest()
    rows = []
    files = sorted((out/"rows").glob("*.json"))
    if [p.name for p in files] != [f"{i:03d}.json" for i in range(len(files))]:
        raise ValueError("Checkpoint rows must be a contiguous prefix")
    if state is not None and files and (out/STATE).is_file():
        saved = pickle.loads((out/STATE).read_bytes())
        if saved["position"] != len(files) - 1:
            raise ValueError("Saved method state does not match the checkpoint")
        state.load(saved["state"])
    elif state is not None and files:
        raise ValueError("Checkpoint lacks the saved method state")
    for i, prompt in enumerate(manifest["prompts"]):
        path = out/"rows"/f"{i:03d}.json"
        if path.exists():
            row = json.loads(path.read_bytes())
            if (row["signature"], row["position"], row["prompt"], set(row["runs"])) != (
                    signature, i, prompt["id"], set(manifest["arms"])):
                raise ValueError(f"Incompatible checkpoint {path}")
            for arm, run in row["runs"].items():
                remember(banks[arm], prompt["prompt_tokens"], run["tokens"])
            if handoff is not None:
                from frontier_e2e_core import Handoff
                for arm, saved_handoff in row.get("handoff", {}).items():
                    handoff[arm] = Handoff().load(saved_handoff)
            rows.append(row)
            continue
        if deadline is not None and clock() > deadline:
            write_results(out, manifest, rows, paired)
            print(f"Time budget reached after {len(rows)} prompts; resume from {out/ARCHIVE}", flush=True)
            return rows, False
        order = arm_order(i, manifest["arms"], balanced=manifest.get("suite") in BALANCED_SUITES)
        runs = {}
        for arm in order:
            bank, select_ms = banks[arm], 0.
            if hasattr(bank, "for_prompt"):
                start = perf_counter()
                bank = bank.for_prompt(prompt["prompt_tokens"])
                select_ms = 1000*(perf_counter()-start)
            run = infer(prompt["prompt_tokens"], bank, arm)
            counts = run["counts"]
            if select_ms:
                counts["memory_select_ms"] = select_ms
                counts["wall_ms"] += select_ms
            if not 0 < len(run["tokens"]) <= manifest["max_new"]:
                raise ValueError(f"Invalid output length: {prompt['id']} {arm}")
            start = perf_counter()
            remember(banks[arm], prompt["prompt_tokens"], run["tokens"])
            counts["index_update_ms"] = 1000*(perf_counter()-start)
            counts["wall_ms"] += counts["index_update_ms"]
            runs[arm] = run
            print(f"{i+1}/{len(manifest['prompts'])} {prompt['id']} {arm} {counts['wall_ms']/1000:.2f}s "
                  f"Q={counts.get('draft_forwards', 0)} P={counts.get('rounds', 0)} tok={len(run['tokens'])}",
                  flush=True)
        exact, diff, mismatch = compare_to_reference(runs, prompt["prompt_tokens"], diagnose,
                                                     reference_arm(manifest["arms"], manifest.get("reference", REFERENCE)))
        row = dict(position=i, signature=signature, prompt=prompt["id"], dataset=prompt["dataset"], order=order,
                   runs=runs, exact=exact, first_difference=diff, mismatch=mismatch)
        if annotate is not None:
            row["annotation"] = annotate(prompt["prompt_tokens"], runs)
        if handoff:
            row["handoff"] = {arm: h.state() for arm, h in handoff.items()}
        if state is not None:
            atomic_bytes(out/STATE, pickle.dumps(dict(position=i, state=state.dump())))
        atomic(path, row)
        rows.append(row)
        if len(rows) % 5 == 0 or len(rows) == len(manifest["prompts"]):
            write_results(out, manifest, rows, paired)
    write_results(out, manifest, rows, paired, finished=True)
    return rows, True


def atomic_bytes(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def replay_session(out, manifest, real_zip, arms, make_bank, q, eos, limit, refs=("self", "target")):
    """Extension 1: replay a finished session without P. For each arm and each prompt, in the session's order, the tree
    decoder runs with Q only and every verification answered from an output text: 'self' = the arm's own output in that
    session (tests that the decode is a function of Q and the text), 'target' = the session's target_ar output (what a
    user who has only AR outputs would replay). Banks start as in the session and learn the replayed text; every arm
    starts with fresh stop and ranking state, as after the session's warm-up. Writes replay.json."""
    from frontier_e2e_core import HANDOFF, RANKERS, run as core_run
    from gb10_forecast import suite_rows
    real_manifest, rows = suite_rows(real_zip)
    if [p["id"] for p in real_manifest["prompts"]] != [p["id"] for p in manifest["prompts"]] or len(rows) != len(
            manifest["prompts"]):
        raise ValueError("The session to replay has other prompts, or is unfinished")
    report = dict(session=str(real_zip), session_revision=real_manifest.get("revision"), refs=list(refs), arms={})
    for ref in refs:
        for arm in arms:
            HANDOFF.clear()
            RANKERS.clear()
            bank = make_bank(arm)
            per = []
            for prompt, row in zip(manifest["prompts"], rows):
                text = row["runs"][arm if ref == "self" else REFERENCE]["tokens"]
                sim = core_run(q, None, list(prompt["prompt_tokens"]), bank, eos, limit, arm, oracle=list(text))
                assert sim["tokens"] == list(text)
                remember(bank, prompt["prompt_tokens"], sim["tokens"])
                real = row["runs"][arm]
                sc, rc = sim["counts"], real["counts"]
                per.append(dict(prompt=prompt["id"], sim_q=sc["draft_forwards"], real_q=rc["draft_forwards"],
                                sim_rounds=sc["rounds"], real_rounds=rc["rounds"], tokens=len(text),
                                real_tokens=len(real["tokens"]),
                                same_drafts=[list(r["draft"]) for r in sim["rounds"]] == [list(r["draft"])
                                                                                       for r in real["rounds"]]
                                if real.get("rounds") else None,
                                same_trees=[(list(r["draft"]), sorted(map(list, r["branches"])), r["q_packets"])
                                            for r in sim["rounds"]] == [
                                    (list(r["draft"]), sorted(map(list, r["branches"])), r["q_packets"])
                                    for r in real["rounds"]] if real.get("rounds") else None,
                                real_matches_target=real["tokens"] == row["runs"][REFERENCE]["tokens"],
                                sim_draft_ms=sc.get("draft_ms", 0.)))
            report["arms"][f"{arm}|{ref}"] = per
            exact = sum(r["sim_q"] == r["real_q"] and r["sim_rounds"] == r["real_rounds"] for r in per)
            print(f"replay {arm} ref={ref}: Q and P counts equal on {exact}/{len(per)} prompts; "
                  f"Q total {sum(r['sim_q'] for r in per)} vs {sum(r['real_q'] for r in per)}", flush=True)
            atomic(out/"replay.json", report)
    report["finished"] = True
    atomic(out/"replay.json", report)
    return report


def make_infer(q, p, eos, limit, state, rest=None, measure=True, drafters=None, rest_mem=None, pairs=None):
    """One callable for every arm; all timings include prefill and are GPU-synchronised.
    `state` is a RunState with the cross-prompt objects; `rest` a RestProposer for the REST arm. `pairs` maps an arm
    prefix (e.g. 'fp16') to another (drafter, target) pair: 'fp16:fuse_only' runs fuse_only with that pair."""
    import torch
    from benchmark_dllm_ar32 import CachedTarget
    from benchmark_retrieval_alignment import rollout
    from consensus_tree_core import sync
    from frontier_e2e_core import Index, run
    from ouro_qwen import ouroboros_rollout
    from related_baselines import hf_generate, target_only

    def target_ar(prompt, limit, p=p):
        sync()
        start = perf_counter()
        target = CachedTarget(p, list(prompt))
        sync()
        prefilled = perf_counter()
        tokens = [target.next_token]
        while len(tokens) < limit and tokens[-1] not in eos:
            tokens.extend(target.forward(tokens[-1:]))
        sync()
        end = perf_counter()
        counts = dict(wall_ms=1000*(end-start), prefill_ms=1000*(prefilled-start),
                      verify_ms=1000*(end-prefilled), rounds=len(tokens), draft_forwards=0, accepted=0)
        return dict(tokens=tokens, counts=counts, rounds=[])

    def call(prompt, bank, arm, limit=limit):
        prefix, _, rest_arm = arm.partition(":")
        if pairs and prefix in pairs:
            q_, p_ = pairs[prefix]
            if rest_arm == "target_ar":
                return target_ar(prompt, limit, p_)
            return run(q_, p_, list(prompt), bank, eos, limit, rest_arm)
        if arm == "target_ar":
            return target_ar(prompt, limit)
        if arm == "vanilla_sd":
            return rollout(q, p, list(prompt), eos, limit, "A", Index(), None)
        if arm in OURO:
            gamma = 16 if arm == "ouro16_hist" else 4
            pool = {"ouro4_hist": state.ouro, "ouro16_hist": state.ouro16, "ouro4_hist+mem_all": state.ouro_mem}.get(arm)
            res = ouroboros_rollout(q, p, list(prompt), eos, limit, gamma, shared_bank=pool)
            counts = dict(res["counts"])
            counts.update(rounds=counts.get("verify_rounds", 0), accepted=counts.get("accept", 0))
            return dict(tokens=res["token_ids"], counts=counts, rounds=res["rounds"])
        if arm == "hf_assisted":
            return hf_generate(p, prompt, eos, limit, assistant=q)
        if arm == "hf_pld":
            return hf_generate(p, prompt, eos, limit, lookup=10)
        if arm == "suffix_decoding":
            return target_only(p, prompt, eos, limit, state.suffix)
        if arm == "suffix_decoding+mem_all":
            return target_only(p, prompt, eos, limit, state.suffix_mem)
        if arm == "rest+mem_all":
            return target_only(p, prompt, eos, limit, rest_mem)
        if arm == "token_recycling":
            return target_only(p, prompt, eos, limit, state.recycling)
        if arm == "rest":
            return target_only(p, prompt, eos, limit, rest)
        drafter, base = drafter_of(arm)
        if drafter is not None:
            from frontier_e2e_core import BASE as CORE_BASE
            register_drafter_arms()
            return run(drafters[drafter], p, list(prompt), bank, eos, limit, CORE_BASE if base == CORE_BASE else arm)
        return run(q, p, list(prompt), bank, eos, limit, arm)

    def infer(prompt, bank, arm, limit=limit):
        if not measure:
            return call(prompt, bank, arm, limit)
        from device_profile import gpu_indices
        before = [torch.cuda.memory_allocated(i) for i in gpu_indices()]
        for i in gpu_indices():
            torch.cuda.reset_peak_memory_stats(i)
        result = call(prompt, bank, arm, limit)
        for i in gpu_indices():
            result["counts"][f"peak_extra_gpu{i}_bytes"] = torch.cuda.max_memory_allocated(i) - before[i]
        return result

    return infer


def build_state(suite, p, data, seed_docs, suffix_build, memory_docs=()):
    from ouroboros_reference.cache_engine import CacheEngine
    from ouro_qwen import LEVEL, WINDOW

    if suite == "main":
        return RunState(ouro=CacheEngine(LEVEL, WINDOW))
    if suite == "placement":
        return RunState(ouro=CacheEngine(LEVEL, WINDOW), ouro16=CacheEngine(LEVEL, WINDOW))
    if suite in TABLE_SUITES:
        from build_suffix_decoding import load as load_suffix
        from frontier_e2e_core import RANKERS
        from related_baselines import SuffixProposer, TokenRecyclingProposer
        return RunState(ouro=CacheEngine(LEVEL, WINDOW) if suite == "table_qwen" else None,
                        recycling=TokenRecyclingProposer(p.config.vocab_size),
                        suffix=SuffixProposer(load_suffix(suffix_build), seed_documents=seed_docs), rankers=RANKERS)
    if suite == "staged":
        from ouro_qwen import corpus_pool
        return RunState(ouro=CacheEngine(LEVEL, WINDOW), ouro_mem=corpus_pool(memory_docs))
    if suite in DRAFTER_SUITES or (suite in MEMORY_SUITES and suite != "related_mem"):
        return RunState()
    from build_suffix_decoding import load as load_suffix
    from related_baselines import SuffixProposer, TokenRecyclingProposer
    if suite == "related_mem":
        cache = load_suffix(suffix_build)
        return RunState(suffix=SuffixProposer(cache, seed_documents=seed_docs),
                        suffix_mem=SuffixProposer(cache, seed_documents=list(seed_docs) + list(memory_docs)))
    if suite in MEMORY_SUITES:
        return RunState()
    return RunState(recycling=TokenRecyclingProposer(p.config.vocab_size),
                    suffix=SuffixProposer(load_suffix(suffix_build), seed_documents=seed_docs))


def seed_bank(index_factory, data, domains=WORKLOADS["math"]["domains"]):
    """The seed documents (first eight of each evaluation domain) as a warmed index."""
    bank, seen = index_factory(), Counter()
    for record in data["corpus"]:
        domain = record["id"].split(":")[0]
        if seen[domain] < 8:
            seen[domain] += 1
            bank.append([], record["token_ids"])
    if seen != {d: 8 for d in domains}:
        raise ValueError(f"Seed data must supply eight completions for each of {domains}")
    for key in bank.table:
        bank.hits(key)
    return bank


def seed_documents(data):
    docs, seen = [], Counter()
    for record in data["corpus"]:
        domain = record["id"].split(":")[0]
        if seen[domain] < 8:
            seen[domain] += 1
            docs.append(record["token_ids"])
    return docs


def prepare_rest(out, tokenizer, revisions, memory_docs=None):
    """REST proposer over GSM8K/MATH train solutions; with `memory_docs`, a second proposer whose datastore also
    holds every memory-corpus document (prompt turn + output), REST's own datastore form."""
    from related_baselines import RestDatastore, RestProposer, build_rest_tokens

    stream, sources = build_rest_tokens(tokenizer, revisions)
    start = perf_counter()
    proposer = RestProposer(RestDatastore(stream))
    timing = {"build_s": round(perf_counter() - start, 3)}
    extra = None
    if memory_docs is not None:
        more = [t for d in memory_docs for t in list(d["prompt_tokens"]) + list(d["output_tokens"])]
        start = perf_counter()
        extra = (RestProposer(RestDatastore(stream + more)),
                 dict(tokens=len(stream) + len(more), memory_tokens=len(more), documents=len(memory_docs),
                      sha256=sha256(np.asarray(stream + more, np.int64).tobytes()).hexdigest()))
        timing["build_mem_s"] = round(perf_counter() - start, 3)
    # Setup latency varies between sessions. Only deterministic datastore metadata goes into
    # the manifest, which also signs each completed prompt and validates ZIP restores.
    atomic(out/REST_SETUP, timing)
    meta = dict(tokens=len(stream), sha256=sha256(np.asarray(stream, np.int64).tobytes()).hexdigest(),
                sources=sources, search="spans 16..2, k=5000, continuation 10, top-64, cut_to_choices")
    return (proposer, meta) if extra is None else (proposer, meta, extra)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--suite", choices=tuple(SUITES), default="main")
    parser.add_argument("--max-new", type=int, default=256, choices=range(1, 1025))
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--hours", type=float, default=11.0,
                        help="stop cleanly before starting a prompt after this many hours (Kaggle limit 12h)")
    parser.add_argument("--bundle", type=Path, help="corpus bundle (memory_corpus.zip) of memory_llama/memory_code")
    parser.add_argument("--replay-of", type=Path,
                        help="Extension 1: replay this finished session of the same suite without P (writes replay.json)")
    parser.add_argument("--replay-arms", default=",".join(REPLAY_ARMS))
    args = parser.parse_args()
    if (args.suite in BUNDLE_SUITES) != (args.bundle is not None):
        parser.error(f"--bundle is required for {BUNDLE_SUITES} and only for them")
    started = perf_counter()
    family, workload = suite_family(args.suite), suite_workload(args.suite)
    domains = HOLDOUT_DOMAINS if workload == "mixed" else WORKLOADS[workload]["domains"]
    bundle = bundle_corpus = None
    if args.bundle:
        bundle, data, bundle_corpus, bundle_sha = load_bundle(args.bundle)
        expected = (family, BUNDLE_WORKLOAD.get(args.suite, workload))
        if (bundle["family"], bundle["workload"]) != expected:
            raise ValueError(f"{args.bundle} is a {bundle['family']}/{bundle['workload']} bundle, not {expected}")
        if workload == "mixed":     # math half: the pinned seed data; code half: the bundle's seeds and outputs
            math_data = load_data(args.input)
            if sorted(math_data["eos"]) != sorted(data["eos"]):
                raise ValueError("The math data and the code bundle disagree on EOS")
            data = dict(prompts=math_data["prompts"] + data["prompts"], eos=data["eos"],
                        excluded_ids=list(math_data.get("excluded_ids", ())) + list(data["excluded_ids"]),
                        corpus=math_data["corpus"] + data["corpus"])
    else:
        data = load_data(args.input)

    import torch
    import transformers
    from huggingface_hub import snapshot_download
    from threadpoolctl import threadpool_limits
    from benchmark_dllm_ar32 import decode_ar
    from frontier_e2e_core import ADAEDL, ARMS as FRONTIER_ARMS, COST_PRIOR, DRAFT, EXTRA, HANDOFF, HAZARD_PRIOR, WIDTH
    from frontier_e2e_core import Index
    from ouro_qwen import LEVEL, WINDOW
    from retrieval_ouro_report import paired
    from suffix_lab.runtime import load_model, load_target, tokenizers

    import device_profile
    gpu_names = device_profile.check(torch)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    lock = json.loads((ROOT/"source-lock.json").read_text())
    AR, TARGET = FAMILIES[family]["drafter"], FAMILIES[family]["target"]
    revisions = bundle["models"] if bundle else lock["models"]
    if args.suite == "fp32_small":
        AR, TARGET = FP32_MODELS
        revisions = lock["models"] | lock["drafter_models"]
    if bundle and revisions[TARGET] != bundle["target"]["revision"]:
        raise ValueError("Bundle manifest disagrees with itself on the target revision")
    paths = {name: snapshot_download(name, revision=revisions[name],
                                    allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"])
             for name in (AR, TARGET)}
    tokenizer, identity = tokenizers(paths, TARGET)
    if bundle and sha256(tokenizer.chat_template.encode()).hexdigest() != bundle["chat_template_sha256"]:
        raise ValueError("Chat template differs from the one the bundle was made with")
    excluded = {record["id"] for record in data["corpus"] + data["prompts"]} | set(data.get("excluded_ids", ()))
    prompt_config = SUITE_CONFIG[args.suite]
    dataset_revisions = lock["datasets"] | (bundle["datasets"] if bundle else {})
    per_domain = PROMPTS_PER_DOMAIN[args.suite]
    if workload == "mixed":
        prompts = plan_mixed(tokenizer, dataset_revisions, excluded, prompt_config)
        expected_counts = json.loads(prompt_config.read_text())["counts"]
    else:
        prompts = plan(tokenizer, dataset_revisions, excluded, prompt_config, domains, per_domain=per_domain)
        if args.suite in ORDER_SEEDS:   # same prompts, an independent stream order; every store starts empty again
            Random(ORDER_SEEDS[args.suite]).shuffle(prompts)
        expected_counts = {d: per_domain for d in domains}
    if Counter(prompt["dataset"] for prompt in prompts) != expected_counts:
        raise ValueError(f"{args.suite} requires {expected_counts} prompts")
    calibration_limit = device_profile.prompt_limit()
    if calibration_limit is not None:   # GB10 calibration pass: the first N prompts of the same plan
        prompts = prompts[:calibration_limit]
    drafters, drafter_info = {}, {}
    if args.suite in DRAFTER_SUITES:
        from transformers import AutoTokenizer

        revisions = lock["models"] | lock["drafter_models"]
        for key, (name, device) in DRAFTERS.items():
            revision = revisions[name]
            path = paths[name] if name in paths else snapshot_download(
                name, revision=revision,
                allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"])
            if AutoTokenizer.from_pretrained(path, local_files_only=True).get_vocab() != tokenizer.get_vocab():
                raise ValueError(f"{name} does not share the target tokenizer")
            drafters[key] = load_model(path, device)
            drafter_info[key] = dict(model=name, revision=revision, device=device,
                                     layers=drafters[key].config.num_hidden_layers,
                                     hidden=drafters[key].config.hidden_size)
        q = None
    elif args.suite != "fp32_small":
        q = load_model(paths[AR], device_profile.drafter_device())
    pairs = None
    if args.suite == "fp32_small":
        # Small pair, each model once in FP32 and once in FP16: targets on cuda:0, drafters on cuda:1.
        from transformers import AutoModelForCausalLM

        def load(path, device, dtype):
            return AutoModelForCausalLM.from_pretrained(path, local_files_only=True, torch_dtype=dtype,
                                                        device_map={"": device}, attn_implementation="sdpa").eval()
        q, p = load(paths[AR], "cuda:1", torch.float32), load(paths[TARGET], "cuda:0", torch.float32)
        pairs = {"fp16": (load(paths[AR], "cuda:1", torch.float16), load(paths[TARGET], "cuda:0", torch.float16))}
    else:
        # Both smaller drafters share cuda:0 during a swap, and 3B sits on cuda:1.
        p, _, _ = load_target(paths[TARGET], dict(target_precision="fp16", target_gpu0_layers=GPU0_LAYERS[args.suite],
                                                  exclude_inter_gpu_transfer_time=False,
                                                  single_device=device_profile.single()))
    eos = set(data["eos"])
    config = json.loads(prompt_config.read_text())
    arms, _ = SUITES[args.suite]
    out = args.output
    (out/"rows").mkdir(parents=True, exist_ok=True)
    rest, extra = None, {}
    corpus, common = [], frozenset()
    if args.suite in MEMORY_SUITES:
        register_memory_arms()
        corpus = bundle_corpus if bundle else load_corpus(MEMORY_CORPUS, MEMORY_CORPUS_SHA256)
        if workload == "mixed":
            corpus = load_corpus(MEMORY_CORPUS, MEMORY_CORPUS_SHA256) + bundle_corpus
        common = common_tokens([d["prompt_tokens"] for d in corpus] + [p_["prompt_tokens"] for p_ in prompts])
    rest_mem = None
    if args.suite == "related_mem":
        rest, rest_meta, (rest_mem, rest_mem_meta) = prepare_rest(
            out, tokenizer, lock["datasets"] | lock["rest_datasets"], memory_docs=corpus)
        extra = dict(rest_datastore=rest_meta, rest_mem_datastore=rest_mem_meta,
                     suffix_decoding=dict(source="ArcticInference 0.3.0 suffix tree core (vendored)", max_tree_depth=64,
                                          max_spec_tokens=64, max_spec_factor=1.0, max_spec_offset=0.0,
                                          min_token_prob=.1, use_tree_spec=True, seed_documents=16,
                                          global_tree="kept across prompts",
                                          mem_all="global tree also seeded with every memory-corpus output"))
    if args.suite in TABLE_SUITES:
        if "rest" in arms:
            rest, rest_meta = prepare_rest(out, tokenizer, lock["datasets"] | lock["rest_datasets"])
            extra["rest_datastore"] = rest_meta
        extra["round3"] = dict(
            predictions="docs/MEMORY_E2E_PREDICTIONS.vi.md, P58-P64",
            rank="fixed2_rank: the method's tree ranked by a count table over (rank, share bin, depth, sources hitting "
                 "the token, longest context, source kinds), smoothed level by level toward the share, learned online "
                 "from Q's own greedy tokens (scripts/rank_calibration.py), kept across prompts",
            mem_frozen="seed documents + every corpus output, never updated with the arm's outputs (a static store)",
            chain="Staged-SD-style: one retrieved chain per Q forward from the static store",
            suffix_decoding=dict(source="ArcticInference 0.3.0 suffix tree core (vendored)", max_tree_depth=64,
                                 max_spec_tokens=64, max_spec_factor=1.0, max_spec_offset=0.0, min_token_prob=.1,
                                 use_tree_spec=True, seed_documents=16, global_tree="kept across prompts"),
            token_recycling=dict(source="Luowaterbi/TokenRecycling@1b4c05c ported", topk=8, template="2.2.2",
                                 matrix="kept across prompts"),
            hf=dict(transformers=transformers.__version__, pld=dict(prompt_lookup_num_tokens=10,
                    max_matching_ngram_size=2), assisted=dict(num_assistant_tokens=20, schedule="constant",
                    assistant_confidence_threshold=.4)))
    if args.suite == "loo_qwen":
        extra["round3"] = dict(
            predictions="docs/MEMORY_E2E_PREDICTIONS.vi.md, P58-P64",
            leave_one_out=dict(noH="no request history source", noC="fixed2_stop: no store outputs (seeds only)",
                               noX="mem_frozen: the store never learns the arm's own outputs",
                               noR="no rejected-suffix sources"))
    if args.suite == "related":
        rest, rest_meta = prepare_rest(out, tokenizer, lock["datasets"] | lock["rest_datasets"])
        extra = dict(rest_datastore=rest_meta,
                     suffix_decoding=dict(source="ArcticInference 0.3.0 suffix tree core (vendored)", max_tree_depth=64,
                                          max_spec_tokens=64, max_spec_factor=1.0, max_spec_offset=0.0,
                                          min_token_prob=.1, use_tree_spec=True, seed_documents=16,
                                          global_tree="kept across prompts"),
                     token_recycling=dict(source="Luowaterbi/TokenRecycling@1b4c05c ported", topk=8, template="2.2.2",
                                          matrix="kept across prompts"),
                     hf=dict(transformers=transformers.__version__, pld=dict(prompt_lookup_num_tokens=10,
                             max_matching_ngram_size=2), assisted=dict(num_assistant_tokens=20, schedule="constant",
                             assistant_confidence_threshold=.4)),
                     adaedl=ADAEDL)
    if args.suite in REVIEW2_SUITES:
        extra["review2"] = dict(
            predictions="docs/MEMORY_E2E_PREDICTIONS.vi.md, P34-P42",
            mem_frozen="seed documents + every corpus output, never updated with the arm's outputs (a static store)",
            chain="tree policy with one child per node: Q checks one retrieved chain per forward (Staged-SD-style)",
            store="the corpus index is the only retrieval source (no request history, no rejected suffixes)",
            fake="3 fake candidates per non-empty lookup, each weighted as the top hit; real token ids in "
                 "[1000, 61000) chosen by hashing the key, never Q's greedy token in practice",
            ouro_mem="Ouroboros gamma 4 whose phrase pool is filled from the corpus outputs before the first prompt "
                     "(ouro_qwen.corpus_pool), then kept across prompts",
            mem_rand2="the two k-means clusters with their labels permuted at random (numpy seed 0): same sizes, "
                      "same routing by the k-means centres, random content",
            fp16_prefix="fp32_small only: the same arm with the FP16 copies of both models")
    if args.suite in MEMORY_SUITES:
        extra["memory"] = dict(corpus=f"bundle {args.bundle.name}" if bundle else "data/memory_corpus_v1.jsonl.gz",
                               corpus_sha256=bundle_sha if bundle else MEMORY_CORPUS_SHA256,
                               documents=len(corpus), domains=sorted({d["dataset"] for d in corpus}),
                               mem_all="seed documents + every corpus output, then the arm's own outputs",
                               mem_simK="per prompt: seeds + the K most similar documents (prompt token-set Jaccard, "
                                        "tokens in >30% of prompts removed) among corpus + own outputs; selection inside "
                                        "wall time" + ("; lazy per-key merge (memory_bank.LazyIndex)"
                                                       if args.suite != "memory" else "; index rebuilt per prompt"),
                               common_tokens_sha256=sha256(json.dumps(sorted(common)).encode()).hexdigest(),
                               predictions="docs/MEMORY_E2E_PREDICTIONS.vi.md")
    if args.suite == "placement":
        import frontier_e2e_core
        frontier_e2e_core.LOG_HAZARD = True
        extra["logging"] = dict(
            hazard_x="rounds of the stop arms: per drafted token (log p of the token, top-1 minus top-2 log-prob, "
                     "entropy over the top 8), the handoff's own features, rounded to 4 decimals",
            q_top8=f"row annotation: Q's top-{Q_TOP} ids and log-probs (3 decimals) at every position of target_ar's "
                   "output, one teacher-forced Q forward after the timed arms of the prompt",
            predictions="docs/MEMORY_E2E_PREDICTIONS.vi.md, P26-P33")
    clusters = {}
    for arm in arms:
        mode = memory_base(arm)[1]
        if cluster_k(mode) and mode not in clusters:
            clusters[mode] = ClusterBank(Index, seed_documents(data), corpus, k=cluster_k(mode),
                                         shuffle=0 if random_partition(mode) else None)
    if clusters:
        extra["memory"]["mem_clusterK"] = dict(
            method="corpus prompts split once into K clusters: TF-IDF of prompt token ids (fit on the corpus only, "
                   "min_df 2, sublinear tf, smoothed idf, unit rows) and k-means (k-means++ starts, numpy seed 0, best "
                   "of 5 by inertia); one prebuilt index per cluster (seeds + its outputs); a prompt drafts from its "
                   "nearest cluster and its output joins that cluster; routing inside wall time, no per-prompt merge",
            **{mode: bank.describe(corpus) for mode, bank in clusters.items()})
    if drafter_info:
        extra["drafters"] = drafter_info
        extra["drafter_protocol"] = ("pre-registered predictions in docs/DRAFTER_PREDICTIONS.vi.md; thresholds and "
                                     "hazard prior unchanged from the 1.5B drafter")
    manifest = json.loads(canonical(dict(
        revision=args.revision, suite=args.suite, family=family, workload=workload,
        arms=list(arms), reference=reference_arm(arms), base=BASE, method=METHOD,
        prompts=prompts, prompt_config_sha256=sha256(prompt_config.read_bytes()).hexdigest(),
        historical_sha256=config["historical_sha256"],
        settings={arm: asdict(FRONTIER_ARMS[settings_name(arm)]) for arm in arms if settings_name(arm) in FRONTIER_ARMS},
        baselines=dict(target_ar="greedy P with KV cache, one token per call",
                       vanilla_sd="Q drafts 16 tokens one per call, P verifies the chain (rollout arm A)",
                       ouro4_reset=dict(gamma=4, level=LEVEL, window=WINDOW, pool="reset per prompt"),
                       ouro4_hist=dict(gamma=4, level=LEVEL, window=WINDOW, pool="kept across prompts"),
                       **({"ouro16_hist": dict(gamma=16, level=LEVEL, window=WINDOW, pool="kept across prompts, its own")}
                          if "ouro16_hist" in arms else {}), **extra),
        tuning="hazard prior, static tau 0.55 and confidence tau 0.5 chosen on the earlier 100-prompt trace set",
        max_new=args.max_new, draft_length=DRAFT, width=WIDTH, soft_backoff=.35, extra_p_nodes=EXTRA,
        hazard_prior=HAZARD_PRIOR, cost_prior=COST_PRIOR,
        corpus_sha256=(f"{DATA_SHA256}+{bundle_sha}" if workload == "mixed" else bundle_sha) if bundle else DATA_SHA256,
        eos=sorted(eos), seed_documents=len(seed_documents(data)),
        datasets=lock["datasets"] if workload == "math" else {k: dataset_revisions[k] for k in sorted(
            set(bundle["datasets"]) | (set(lock["datasets"]) if workload == "mixed" else set()))},
        models={name: revisions[name] for name in paths}
               | {info["model"]: info["revision"] for info in drafter_info.values()},
        placement=p.hf_device_map, devices=gpu_names, device_profile=device_profile.PROFILE,
        **({"calibration_prompts": calibration_limit} if calibration_limit is not None else {}),
        dtype="float32 (fp16: arms float16)" if pairs else "float16",
        torch=str(torch.__version__), cuda=torch.version.cuda, vocab_sha256=identity["shared_vocab_sha256"])))
    path = out/"manifest.json"
    if path.exists() and json.loads(path.read_bytes()) != manifest:
        raise ValueError("Output directory already contains a different experiment")
    atomic(path, manifest)
    if args.resume:
        restore(out, manifest, args.resume)
    docs = seed_documents(data)
    memory_docs = [d["output_tokens"] for d in corpus]
    state = build_state(args.suite, p, data, docs, out/"suffix_build", memory_docs)

    def diagnose(prompt, reference, other, position):
        return p_choice(p, prompt, reference, other, position)

    with torch.inference_mode(), threadpool_limits(limits=2):
        if not args.replay_of:   # a replay needs no warm-up: P is never called
            warm = tokenizer.apply_chat_template([{"role": "user", "content": "What is 5 + 7?"}],
                                                 tokenize=True, add_generation_prompt=True)
            gold = decode_ar(p, warm, eos, 24)["token_ids"]
            warm_state = build_state(args.suite, p, data, docs, out/"suffix_build", memory_docs)
            warm_infer = make_infer(q, p, eos, 24, warm_state, rest, measure=False, drafters=drafters, rest_mem=rest_mem,
                                    pairs=pairs)
            report = {}
            for arm in arms:
                res = warm_infer(warm, seed_bank(Index, data, domains), arm, 24)
                report[arm] = dict(first_difference=first_difference(gold, res["tokens"]),
                                   wall_ms=res["counts"]["wall_ms"])
            atomic(out/"preflight.json", report)
            HANDOFF.clear()
            from frontier_e2e_core import RANKERS
            RANKERS.clear()
            print("Warmup first differing token vs serial P:",
                  {arm: r["first_difference"] for arm, r in report.items()}, flush=True)
        infer = make_infer(q, p, eos, args.max_new, state, rest, drafters=drafters, rest_mem=rest_mem, pairs=pairs)
        def make_bank(arm):
            base, mode = memory_base(arm)
            if base in P_ONLY or arm in OURO:
                return seed_bank(Index, data, domains)
            if cluster_k(mode):
                return clusters[mode]
            if select_k(mode):
                return SelectBank(Index, docs, corpus, common, k=select_k(mode), lazy=args.suite != "memory")
            bank = seed_bank(Index, data, domains)
            if mode == "mem_frozen":
                for record in corpus:
                    bank.append([], record["output_tokens"])
                for key in bank.table:
                    bank.hits(key)
                bank.frozen = True
                return bank
            if mode == "mem_all":
                for record in corpus:
                    bank.append([], record["output_tokens"])
                for key in bank.table:
                    bank.hits(key)
            return bank

        if args.replay_of:
            replay_session(out, manifest, args.replay_of, [a for a in args.replay_arms.split(",") if a in arms],
                           make_bank, q, eos, args.max_new)
            print(f"Replay written to {out/'replay.json'}", flush=True)
            return
        annotate = None
        if args.suite == "placement":
            def annotate(prompt, runs):
                return dict(q_top8=q_top(q, prompt, runs[REFERENCE]["tokens"]))
        rows, finished = evaluate(out, manifest, {arm: make_bank(arm) for arm in arms}, infer, paired,
                                  handoff=HANDOFF, state=state, diagnose=diagnose,
                                  deadline=started + 3600*args.hours, annotate=annotate)
    print(f"{'Completed' if finished else 'Paused after'} {len(rows)} prompts. Results at {out/ARCHIVE}", flush=True)
    if not finished:
        sys.exit(3)


if __name__ == "__main__":
    main()
