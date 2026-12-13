"""Online-memory banks for the E2E memory suite (benchmark_full_eval.py --suite memory).

`mem_all` arms start from the 16 seed documents plus every GSM8K/MATH output of the pinned memory corpus
(data/memory_corpus_v1.jsonl.gz, made by scripts/memory_corpus.py), then add their own outputs as usual.
`mem_sim128` arms rebuild their corpus before every prompt: the seeds plus the 128 documents whose prompts are
most similar to the current prompt (token-set Jaccard, template tokens removed), chosen among the memory corpus
and the arm's own earlier outputs. The selection and rebuild run inside the measured wall time.
"""

from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MEMORY_CORPUS = ROOT/"data/memory_corpus_v1.jsonl.gz"
MEMORY_CORPUS_SHA256 = "c94725d5df191743df8d30981322a357cfba9894eb08dff308270d9c92f44e84"
DOMAINS = ("gsm8k_train", "math_train")
SELECT_K = 128
COMMON_SHARE = 0.3


def memory_base(arm):
    """'fixed2_stop+mem_all' -> ('fixed2_stop', 'mem_all'); other arms -> (arm, None)."""
    base, _, mode = arm.partition("+")
    return base, (mode or None)


def load_corpus(path=MEMORY_CORPUS, expected=MEMORY_CORPUS_SHA256, domains=DOMAINS):
    raw = gzip.decompress(Path(path).read_bytes())
    if expected and sha256(raw).hexdigest() != expected:
        raise ValueError(f"{path} is not the pinned memory corpus")
    docs = [json.loads(line) for line in raw.decode().splitlines() if line.strip()]
    return [d for d in docs if d["dataset"] in domains and d["output_tokens"]]


def common_tokens(prompts, share=COMMON_SHARE):
    df = Counter()
    for p in prompts:
        df.update(set(p))
    return frozenset(t for t, c in df.items() if c > share * len(prompts))


def jaccard(a, b):
    return len(a & b) / max(1, len(a | b))


class SelectBank:
    """Per-prompt corpus: seeds + the k most similar documents (memory corpus + this arm's earlier outputs)."""

    def __init__(self, index_factory, seeds, corpus, common, k=SELECT_K):
        self.factory, self.seeds, self.common, self.k = index_factory, [list(s) for s in seeds], common, k
        self.items = [(self.signature(d["prompt_tokens"]), list(d["output_tokens"])) for d in corpus]
        self.last = None

    def signature(self, prompt):
        return frozenset(set(prompt) - self.common)

    def for_prompt(self, prompt):
        s = self.signature(prompt)
        ranked = sorted(range(len(self.items)), key=lambda i: (-jaccard(s, self.items[i][0]), i))[:self.k]
        bank = self.factory()
        for doc in self.seeds:
            bank.append([], doc)
        for i in ranked:
            bank.append([], self.items[i][1])
        self.last = ranked
        return bank

    def add_output(self, prompt, tokens):
        self.items.append((self.signature(prompt), list(tokens)))

    def append(self, left, ids):  # outputs always arrive through add_output
        raise TypeError("SelectBank needs add_output(prompt, tokens)")
