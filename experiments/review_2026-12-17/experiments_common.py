"""Common data and W32 scoring for CPU experiments on archived drafts."""
from collections import Counter, deque
from functools import cache
import csv
import heapq
import json
from zipfile import ZipFile

from check_replay import ROOT, OUT, Store

SETTINGS = {
    "qwen_math": ("placement", "fuse_only", "memory_corpus.zip"),
    "llama_math": ("llama_staged", "fuse_only+mem_all", "memory_corpus_llama.zip"),
    "llama_adaptive": ("llama", "fixed2_stop", "memory_corpus_llama.zip"),
    "qwen_code": ("code", "fixed2_stop", "memory_corpus_code.zip"),
    "mixed": ("holdout", "fixed2_stop", None),
}

def archive(suffix):
    with ZipFile(ROOT / f"full_eval_results_{suffix}.zip") as z:
        manifest = json.loads(z.read("manifest.json"))
        rows = [
            json.loads(z.read(f"rows/{i:03}.json"))
            for i in range(len(manifest["prompts"]))
        ]
    assert [x["id"] for x in manifest["prompts"]] == [x["prompt"] for x in rows]
    return manifest, rows

def documents(name):
    if name is None:
        return documents("memory_corpus.zip") + documents("memory_corpus_code.zip")
    with ZipFile(ROOT / name) as z:
        if name == "memory_corpus.zip":
            return [
                x for x in map(json.loads, z.open("outputs.jsonl"))
                if x["dataset"] in {"math_train", "gsm8k_train"}
            ]
        return [
            x for x in map(json.loads, z.open("outputs.jsonl"))
            if x.get("role") == "memory"
        ]

def seed_docs(name):
    if name is None:
        return seed_docs("memory_corpus.zip") + seed_docs("memory_corpus_code.zip")
    if name != "memory_corpus.zip":
        with ZipFile(ROOT / name) as z:
            return [
                x["output_tokens"] for x in map(json.loads, z.open("outputs.jsonl"))
                if x.get("role") == "seed"
            ]
    with ZipFile(ROOT / "output" / "retrieval_alignment_kaggle_input.zip") as z:
        corpus = json.loads(z.read("retrieval_alignment_data.json"))["corpus"]
    count = Counter()
    out = []
    for item in corpus:
        group = item["id"].split(":")[0]
        if count[group] < 8:
            out.append(item["token_ids"])
            count[group] += 1
    assert len(out) == 16
    return out

def populated(docs):
    store = Store()
    for doc in docs:
        store.extend((), doc)
    return store

def round_states(info, run, manifest):
    ctx = tuple(info["prompt_tokens"])
    hist = populated([ctx])
    recent = deque(maxlen=4)
    eos = set(manifest["eos"])
    for rnd in run["rounds"]:
        off = rnd["offset"]
        assert len(ctx) == len(info["prompt_tokens"]) + off
        draft = tuple(rnd["draft"])
        budget = min(manifest["draft_length"], manifest["max_new"] - off)
        yield rnd, ctx[-4:], draft, budget, hist, tuple(reversed(recent))
        cut = rnd["main_accepted"] + 1
        tail = draft[cut:]
        tail = tail[:next((i for i, t in enumerate(tail) if t in eos), len(tail))]
        if tail:
            store = Store()
            store.extend(ctx + draft[:cut], tail)
            recent.append(store)
        hist.extend(ctx, rnd["emitted"])
        ctx += tuple(rnd["emitted"])

def edges(ctx, stores):
    weights = Counter()
    for store, weight in stores:
        key = ctx
        while key and key not in store.d:
            key = key[1:]
        if not key:
            continue
        factor = weight * 4**len(key)
        for token, score in store.scores(key):
            weights[token] += factor * score
        if len(key) > 1 and key[1:] in store.d:
            for token, score in store.scores(key[1:]):
                weights[token] += factor * 0.35 * score
    return weights

def round_costs(ctx, draft, horizon, stores, eos, modes=("production",), decoy_strength=None):
    """Greedy policy or optimal matching path under the same top-6 constraint."""
    @cache
    def candidates(key):
        w = edges(key, stores)
        if w and decoy_strength is not None:
            high = max(w.values())
            w.update({t: decoy_strength*high for t in (-1, -2, -3)})
        total = w.total()
        return tuple((tok, prob, total) for tok, prob in w.most_common(6) if prob > 0)

    def production():
        i = calls = 0
        while i < len(draft):
            heap = []
            depth = horizon - i - 1
            prefix = (ctx + draft[:i])[-4:]
            def expand(path, score):
                for token, weight, total in candidates((prefix + path)[-4:]):
                    heapq.heappush(heap, (-score * weight / total, path + (token,)))
            if depth > 0:
                expand((), 1.0)
            j = i
            for _ in range(32):
                if not heap or j + 1 >= len(draft) or draft[j] in eos:
                    break
                neg, path = heapq.heappop(heap)
                if path == draft[i:j+1]:
                    j += 1
                if len(path) < depth:
                    expand(path, -neg * .85)
            i = j + 1
            calls += 1
        return calls

    def optimal(early_boundary):
        # A path with just the matching prefix satisfies the same budget.
        # Prefixes can be shortened by the oracle. DP also allows a choice of
        # where the next packet starts, using exactly the same logged Q tokens.
        n = len(draft)
        reachable_edges = [
            tok not in eos and any(child == tok for child, _, _ in candidates((ctx + draft[:i])[-4:]))
            for i, tok in enumerate(draft)
        ]
        cost = [0] * (n + 1)
        for i in range(n - 1, -1, -1):
            j = i
            while j - i < 32 and j + 1 < min(n, horizon) and reachable_edges[j]:
                j += 1
            cost[i] = 1 + (min(cost[i+1:j+2]) if early_boundary else cost[j+1])
        return cost[0]

    return tuple(production() if mode == "production" else optimal(mode == "oracle") for mode in modes)

def output_csv(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
