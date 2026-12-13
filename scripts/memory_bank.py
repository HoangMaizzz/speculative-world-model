"""Online-memory banks for the E2E memory suite (benchmark_full_eval.py --suite memory).

`mem_all` arms start from the 16 seed documents plus every GSM8K/MATH output of the pinned memory corpus
(data/memory_corpus_v1.jsonl.gz, made by scripts/memory_corpus.py), then add their own outputs as usual.
`mem_sim128` arms rebuild their corpus before every prompt: the seeds plus the 128 documents whose prompts are
most similar to the current prompt (token-set Jaccard, template tokens removed), chosen among the memory corpus
and the arm's own earlier outputs. The selection and rebuild run inside the measured wall time.
"""

from collections import Counter, defaultdict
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


def select_k(mode):
    """'mem_sim128' -> 128; None for other modes."""
    return int(mode[len("mem_sim"):]) if mode and mode.startswith("mem_sim") else None


def load_corpus(path=MEMORY_CORPUS, expected=MEMORY_CORPUS_SHA256, domains=DOMAINS):
    raw = gzip.decompress(Path(path).read_bytes())
    if expected and sha256(raw).hexdigest() != expected:
        raise ValueError(f"{path} is not the pinned memory corpus")
    docs = [json.loads(line) for line in raw.decode().splitlines() if line.strip()]
    return [d for d in docs if d["dataset"] in domains and d["output_tokens"]]


def load_bundle(path):
    """A finished generality bundle (memory_corpus.zip of protocol memory-bundle-v2, or a folder holding one).
    Returns (manifest, seed data in the shape of benchmark_online_corpus.load_data, memory documents, sha256 of
    outputs.jsonl). Seeds come in the manifest's seed order; memory documents keep the generation order."""
    from zipfile import ZipFile

    path = Path(path)
    if path.is_dir():
        found = sorted(path.rglob("memory_corpus.zip"))
        if len(found) != 1:
            raise ValueError(f"Expected exactly one memory_corpus.zip under {path}, found {len(found)}")
        path = found[0]
    with ZipFile(path) as z:
        manifest = json.loads(z.read("manifest.json"))
        raw = z.read("outputs.jsonl")
    if manifest.get("protocol") != "memory-bundle-v2":
        raise ValueError(f"{path} is not a generality bundle (protocol {manifest.get('protocol')!r})")
    if not manifest.get("finished") or manifest.get("smoke"):
        raise ValueError(f"{path} is unfinished or a smoke run; finish the corpus stage first")
    records = {}
    for line in raw.decode().splitlines():
        if line.strip():
            r = json.loads(line)
            records[r["id"]] = r
    planned = [p["id"] for p in manifest["prompts"]]
    if set(records) != set(planned):
        raise ValueError(f"{path}: outputs do not match the planned prompts")
    seeds = [records[i] for i in manifest["seed_ids"]]
    data = dict(prompts=[], eos=manifest["eos"], excluded_ids=manifest["excluded_ids"],
                corpus=[dict(id=r["id"], dataset=r["dataset"], token_ids=r["output_tokens"]) for r in seeds])
    memory = [records[i] for i in planned if records[i]["role"] == "memory" and records[i]["output_tokens"]]
    return manifest, data, memory, sha256(raw).hexdigest()


def common_tokens(prompts, share=COMMON_SHARE):
    df = Counter()
    for p in prompts:
        df.update(set(p))
    return frozenset(t for t, c in df.items() if c > share * len(prompts))


def jaccard(a, b):
    return len(a & b) / max(1, len(a | b))


def doc_table(ids):
    """The (context key -> next tokens) entries that Index.append([], ids) would add, kept per document."""
    table, ctx = defaultdict(list), []
    for token in ids:
        for n in range(1, len(ctx) + 1):
            table[tuple(ctx[-n:])].append(token)
        ctx = (ctx + [token])[-4:]
    return {k: tuple(v) for k, v in table.items()}


class LazyTable:
    """Read-only union of per-document tables, merged one key at a time on first use. A key's Counter has the
    same counts and the same first-seen order as an Index built by appending the documents in the same order,
    so retrieval (including most_common tie-breaks) is identical; only the keys a decode touches are merged."""

    def __init__(self, docs):
        self.docs, self.memo = docs, {}

    def get(self, key, default=None):
        counts = self.memo.get(key)
        if counts is None:
            counts = Counter()
            for doc in self.docs:
                tokens = doc.get(key)
                if tokens:
                    counts.update(tokens)
            self.memo[key] = counts
        return counts if counts else default

    def __contains__(self, key):
        return self.get(key) is not None

    def __getitem__(self, key):
        counts = self.get(key)
        return counts if counts is not None else Counter()


class LazyIndex:
    """Index-compatible view (hits, table, cache) over a selection of per-document tables."""

    def __init__(self, docs):
        self.table, self.cache = LazyTable(docs), {}

    def hits(self, ctx):
        for n in range(min(4, len(ctx)), 0, -1):
            k = ctx[-n:]
            if k not in self.table:
                continue
            if k not in self.cache:
                counts = self.table[k]
                den = sum(counts.values()) + 1
                self.cache[k] = [(token, count / den) for token, count in counts.most_common(8)]
            return n, self.cache[k]
        return 0, ()

    def append(self, left, ids):
        raise TypeError("LazyIndex is read-only")


class SelectBank:
    """Per-prompt corpus: seeds + the k most similar documents (memory corpus + this arm's earlier outputs)."""

    def __init__(self, index_factory, seeds, corpus, common, k=SELECT_K, lazy=True):
        self.factory, self.seeds, self.common, self.k, self.lazy = index_factory, [list(s) for s in seeds], common, k, lazy
        self.items = [(self.signature(d["prompt_tokens"]), list(d["output_tokens"])) for d in corpus]
        self.seed_tables = [doc_table(s) for s in self.seeds] if lazy else []
        self.tables = [doc_table(o) for _, o in self.items] if lazy else []
        self.postings = defaultdict(list)
        for i, (sig, _) in enumerate(self.items):
            for t in sig:
                self.postings[t].append(i)
        self.last = None

    def signature(self, prompt):
        return frozenset(set(prompt) - self.common)

    def rank(self, prompt):
        """Indices of the k most similar documents (Jaccard of prompt signatures, ties by index). Documents that
        share no signature token score 0 and fill the remainder in index order, as a full sort would."""
        s = self.signature(prompt)
        shared = Counter()
        for t in s:
            shared.update(self.postings.get(t, ()))
        score = {i: c / (len(s) + len(self.items[i][0]) - c) for i, c in shared.items()}
        ranked = sorted(score, key=lambda i: (-score[i], i))[:self.k]
        if len(ranked) < self.k:
            chosen = set(ranked)
            ranked += [i for i in range(len(self.items)) if i not in chosen][:self.k - len(ranked)]
        return ranked

    def for_prompt(self, prompt):
        ranked = self.rank(prompt)
        self.last = ranked
        if self.lazy:
            return LazyIndex(self.seed_tables + [self.tables[i] for i in ranked])
        bank = self.factory()
        for doc in self.seeds:
            bank.append([], doc)
        for i in ranked:
            bank.append([], self.items[i][1])
        self.last = ranked
        return bank

    def add_output(self, prompt, tokens):
        sig = self.signature(prompt)
        for t in sig:
            self.postings[t].append(len(self.items))
        self.items.append((sig, list(tokens)))
        if self.lazy:
            self.tables.append(doc_table(tokens))

    def append(self, left, ids):  # outputs always arrive through add_output
        raise TypeError("SelectBank needs add_output(prompt, tokens)")
