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
    if path.is_dir() and (path/"manifest.json").is_file() and (path/"outputs.jsonl").is_file():
        manifest = json.loads((path/"manifest.json").read_bytes())    # a bundle Kaggle unpacked on upload
        raw = (path/"outputs.jsonl").read_bytes()
    else:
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


def cluster_k(mode):
    """'mem_cluster2' -> 2, 'mem_rand2' (random partition, same sizes and routing) -> 2; None for other modes."""
    for name in ("mem_cluster", "mem_rand"):
        if mode and mode.startswith(name):
            return int(mode[len(name):])
    return None


def random_partition(mode):
    return bool(mode) and mode.startswith("mem_rand")


class TfidfSpace:
    """TF-IDF over prompt token ids, fit on the memory corpus prompts only (no labels): tokens found in at least
    `min_df` prompts, sublinear term frequency 1 + log(tf), smoothed idf log((1 + n) / (1 + df)) + 1, rows of unit
    length. A prompt with no known token gets an all-zero row."""

    def __init__(self, prompts, min_df=2):
        import numpy as np

        df = Counter()
        for p in prompts:
            df.update(set(p))
        vocab = sorted(t for t, c in df.items() if c >= min_df)
        self.col = {t: i for i, t in enumerate(vocab)}
        n = len(prompts)
        self.idf = np.array([np.log((1 + n) / (1 + df[t])) + 1 for t in vocab])
        self.dim = len(vocab)

    def row(self, prompt):
        import numpy as np

        tf = Counter(self.col[t] for t in prompt if t in self.col)
        cols = np.array(sorted(tf), dtype=np.int64)
        vals = np.array([1 + np.log(tf[c]) for c in cols.tolist()]) * self.idf[cols] if len(cols) else np.zeros(0)
        norm = np.sqrt((vals ** 2).sum())
        return cols, (vals / norm if norm > 0 else vals)

    def matrix(self, prompts):
        """Rows as CSR arrays (indptr, indices, data)."""
        import numpy as np

        rows = [self.row(p) for p in prompts]
        indptr = np.concatenate([[0], np.cumsum([len(c) for c, _ in rows])]).astype(np.int64)
        indices = np.concatenate([c for c, _ in rows]) if rows else np.zeros(0, np.int64)
        data = np.concatenate([v for _, v in rows]) if rows else np.zeros(0)
        return indptr, indices.astype(np.int64), data


def _sq_dist(csr, centers):
    """Squared Euclidean distance of every CSR row to every dense center (n x k)."""
    import numpy as np

    indptr, indices, data = csr
    n = len(indptr) - 1
    owner = np.repeat(np.arange(n), np.diff(indptr))
    row_sq = np.bincount(owner, weights=data ** 2, minlength=n)
    dots = np.stack([np.bincount(owner, weights=data * c[indices], minlength=n) for c in centers], axis=1)
    return np.maximum(row_sq[:, None] - 2 * dots + (centers ** 2).sum(1)[None, :], 0.)


def kmeans(csr, dim, k, seed=0, n_init=5, max_iter=100):
    """Lloyd's k-means with k-means++ starts on CSR rows, deterministic for a given seed (numpy PCG64): the
    best of `n_init` runs by inertia, ties to the earlier run; assignment ties go to the lower cluster index; an
    empty cluster keeps its previous center. Returns (labels, centers)."""
    import numpy as np

    indptr, indices, data = csr
    n = len(indptr) - 1
    if n < k:
        raise ValueError(f"Cannot split {n} documents into {k} clusters")

    def dense(i):
        v = np.zeros(dim)
        v[indices[indptr[i]:indptr[i + 1]]] = data[indptr[i]:indptr[i + 1]]
        return v

    rng = np.random.default_rng(seed)
    best = None
    for _ in range(n_init):
        centers = [dense(int(rng.integers(n)))]
        for _ in range(1, k):
            d2 = _sq_dist(csr, np.array(centers)).min(1)
            total = d2.sum()
            pick = int(rng.choice(n, p=d2 / total)) if total > 0 else int(rng.integers(n))
            centers.append(dense(pick))
        centers, labels = np.array(centers), None
        for _ in range(max_iter):
            new = _sq_dist(csr, centers).argmin(1)
            if labels is not None and np.array_equal(new, labels):
                break
            labels = new
            owner = np.repeat(labels, np.diff(indptr))
            for c in range(k):
                count = int((labels == c).sum())
                if count:
                    mask = owner == c
                    centers[c] = np.bincount(indices[mask], weights=data[mask], minlength=dim) / count
        inertia = _sq_dist(csr, centers)[np.arange(n), labels].sum()
        if best is None or inertia < best[0]:
            best = (inertia, labels.copy(), centers.copy())
    return best[1], best[2]


class ClusterBank:
    """Memory split once into k clusters of the corpus prompts (TfidfSpace + kmeans, no labels). Each cluster is
    a prebuilt index of the seeds plus its corpus outputs, in corpus order. A prompt drafts from the index of its
    nearest cluster, and its output joins that index. Routing is one sparse TF-IDF row and k distances, inside the
    measured wall time; there is no per-prompt merge."""

    def __init__(self, index_factory, seeds, corpus, k=2, seed=0, n_init=5, warm=True, shuffle=None):
        """shuffle: a seed. The k-means labels are then permuted at random before the indexes are built, so each
        index holds a random part of the corpus with the size of a real cluster, while prompts are still routed by
        the k-means centres (the control for the content of the clusters)."""
        import numpy as np

        self.space = TfidfSpace([d["prompt_tokens"] for d in corpus])
        self.labels, self.centers = kmeans(self.space.matrix([d["prompt_tokens"] for d in corpus]),
                                           self.space.dim, k, seed=seed, n_init=n_init)
        self.shuffle = shuffle
        if shuffle is not None:
            self.labels = self.labels.copy()
            np.random.default_rng(shuffle).shuffle(self.labels)
        self.k, self.last, self.routes = k, None, {}
        self.banks = []
        for c in range(k):
            bank = index_factory()
            for doc in seeds:
                bank.append([], list(doc))
            for d, label in zip(corpus, self.labels.tolist()):
                if label == c:
                    bank.append([], list(d["output_tokens"]))
            if warm:
                for key in list(bank.table):
                    bank.hits(key)
            self.banks.append(bank)
        self.sizes = np.bincount(self.labels, minlength=k).tolist()

    def route(self, prompt):
        key = tuple(prompt)
        if key not in self.routes:
            import numpy as np

            cols, vals = self.space.row(prompt)
            csr = (np.array([0, len(cols)]), cols, vals)
            self.routes[key] = int(_sq_dist(csr, self.centers).argmin(1)[0])
        return self.routes[key]

    def for_prompt(self, prompt):
        self.last = self.route(prompt)
        return self.banks[self.last]

    def add_output(self, prompt, tokens):
        self.banks[self.route(prompt)].append([], list(tokens))

    def describe(self, corpus):
        """Cluster sizes and, as a diagnostic only, how each cluster splits by corpus dataset."""
        split = [dict(Counter(d["dataset"] for d, lab in zip(corpus, self.labels.tolist()) if lab == c))
                 for c in range(self.k)]
        return dict(k=self.k, sizes=self.sizes, by_dataset=split, shuffle=self.shuffle,
                    labels_sha256=sha256(json.dumps(self.labels.tolist()).encode()).hexdigest())

    def append(self, left, ids):  # outputs always arrive through add_output
        raise TypeError("ClusterBank needs add_output(prompt, tokens)")
