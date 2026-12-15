"""Drafter/target pairs and workloads for the memory experiments.

Qwen2.5-1.5B -> 7B on GSM8K/MATH-500 is the paper's main setting; its model and dataset revisions are pinned in
source-lock.json. The generality checks add one axis at a time:

* family `llama` (Llama 3.2-1B-Instruct -> Llama 3.1-8B-Instruct) on the same math prompts;
* workload `code` (HumanEval + MBPP test) with the Qwen pair.

Revisions that source-lock.json does not pin are resolved once by the corpus stage (scripts/memory_corpus.py) and
written to its manifest; every later stage reads them from there, so all stages of one setting use the same
weights and data. The Llama repositories are gated: the Kaggle cell passes the user's own HF token (Kaggle
secret HF_TOKEN) through the environment, and nothing here reads, prints or stores it.
"""

FAMILIES = {
    "qwen": dict(target="Qwen/Qwen2.5-7B-Instruct", drafter="Qwen/Qwen2.5-1.5B-Instruct", model_type="qwen2",
                 eval_gpu0_layers=18, corpus_gpu0_layers=14, gated=False),
    # 32 decoder layers; GPU0 holds the embedding + 18 layers (~8.9 GB), GPU1 the other 14 + lm_head + the 1B
    # drafter (~9.6 GB). Without a drafter (corpus stage) the layers are split evenly.
    "llama": dict(target="meta-llama/Llama-3.1-8B-Instruct", drafter="meta-llama/Llama-3.2-1B-Instruct",
                  model_type="llama", eval_gpu0_layers=18, corpus_gpu0_layers=16, gated=True),
}

GSM8K = "openai/gsm8k"
MATH500 = "HuggingFaceH4/MATH-500"
MATH = "EleutherAI/hendrycks_math"
MBPP = "google-research-datasets/mbpp"
HUMANEVAL = "openai/openai_humaneval"
SELF_OSS = "bigcode/self-oss-instruct-sc2-exec-filter-50k"

# Evaluation domains of each workload (100 prompts each) and the datasets they come from.
WORKLOADS = {
    "math": dict(domains=("math500", "gsm8k"), config="configs/full_eval_200.json"),
    "code": dict(domains=("humaneval", "mbpp"), config="configs/full_eval_code_200.json"),
}

# Memory-corpus domains of each workload (scripts/memory_corpus.py) and how many outputs each contributes.
# Code: every MBPP item outside the test split (train/validation/prompt, 474) plus Self-OSS-Instruct tasks up to
# 3,000 documents, matching the math corpus size.
CORPUS_COUNTS = {
    "math": {"gsm8k_train": 1500, "math_train": 1500},
    "code": {"self_oss": 2526},
}
CORPUS_DOMAINS = {"math": ("gsm8k_train", "math_train"), "code": ("mbpp", "self_oss")}
CODE_CORPUS_SIZE = 3000


def family(name):
    if name not in FAMILIES:
        raise ValueError(f"Unknown model family {name!r}; expected one of {sorted(FAMILIES)}")
    return FAMILIES[name]


def humaneval_text(row):
    """HumanEval as a chat request: the signature and docstring inside a Python block."""
    return "Complete the following Python function:\n\n```python\n" + row["prompt"] + "```"


def mbpp_text(row):
    """MBPP prompt in its usual form: the task followed by its asserts."""
    return row["text"].strip() + "\nYour code should pass these tests:\n\n" + "\n".join(row["test_list"])


def eval_rows(domain, revisions):
    """(index -> question text) for an evaluation domain, from the pinned dataset revision."""
    from datasets import load_dataset

    if domain == "math500":
        rows = load_dataset(MATH500, split="test", revision=revisions[MATH500])
        return [r["problem"] for r in rows]
    if domain == "gsm8k":
        rows = load_dataset(GSM8K, name="main", split="test", revision=revisions[GSM8K])
        return [r["question"] for r in rows]
    if domain == "humaneval":
        rows = load_dataset(HUMANEVAL, split="test", revision=revisions[HUMANEVAL])
        return [humaneval_text(r) for r in rows]
    if domain == "mbpp":
        rows = load_dataset(MBPP, "full", split="test", revision=revisions[MBPP])
        return [mbpp_text(r) for r in rows]
    raise ValueError(f"Unknown evaluation domain {domain!r}")
