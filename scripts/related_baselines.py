"""Related-work baselines on the same Qwen2.5-1.5B/7B pair, greedy, same verifier and timing.

* hf_pld, hf_assisted: Hugging Face `generate` (transformers 4.53.3) with prompt lookup decoding
  (Saxena 2023) or assisted generation with Q as the assistant (HF defaults: 20 assistant tokens,
  dynamic confidence threshold 0.4). Official implementations, unmodified.
* suffix_decoding: SuffixDecoding (Oliaro et al. 2025) drafting with the official ArcticInference
  suffix-tree core (vendored in third_party/), tree speculation, defaults of its vLLM integration
  (depth 64, max_spec_factor 1.0, min_token_prob 0.1). Target-only; P verifies the tree.
* token_recycling: Token Recycling (Luo et al., ACL 2025), ported from the official code
  (Luowaterbi/TokenRecycling @1b4c05c, Llama-only): adjacency matrix vocab x 8 kept for the whole run,
  static tree template "2.2.2" (80 nodes), matrix rows replaced by P's top-8 at every tree position.
* rest: REST (He et al., NAACL 2024), ported from the official code (FasterDecoding/REST @154d0f0):
  suffix-array datastore, longest match over spans 16..2, up to 5000 matches, 10-token continuations,
  top-64 prefixes by count, cut_to_choices, greedy. The Rust DraftRetriever is replaced by an
  equivalent numpy search. Datastore: GSM8K train + MATH train solutions (no test prompts).
All target-only methods use the same P tree verifier and KV handling as the rest of the benchmark."""

from collections import Counter
from time import perf_counter

import numpy as np
import torch

from consensus_tree_core import sync
from frontier_e2e_core import compact, packed
from retrieval_alignment_core import LiveTarget

TR_TEMPLATE = (
    [[0], [1], [2], [3], [4], [5], [6], [7],
     [0, 0], [0, 1], [0, 2], [0, 3], [0, 4], [0, 5], [0, 6], [0, 7], [1, 0], [1, 1], [1, 2], [1, 3], [2, 0], [2, 1],
     [2, 2], [3, 0], [3, 1], [4, 0], [5, 0], [6, 0], [7, 0],
     [0, 0, 0], [0, 0, 1], [0, 0, 2], [0, 0, 3], [0, 0, 4], [0, 0, 5], [0, 0, 6], [0, 0, 7], [0, 1, 0], [0, 1, 1],
     [0, 1, 2], [0, 2, 0], [0, 2, 1], [0, 3, 0], [0, 4, 0], [0, 5, 0], [0, 6, 0], [0, 7, 0], [1, 0, 0], [1, 0, 1],
     [1, 1, 0], [2, 0, 0], [3, 0, 0], [4, 0, 0], [5, 0, 0],
     [0, 0, 0, 0], [0, 0, 0, 1], [0, 0, 0, 2], [0, 0, 0, 3], [0, 0, 0, 4], [0, 0, 1, 0], [0, 0, 1, 1], [0, 0, 2, 0],
     [0, 0, 3, 0], [0, 0, 4, 0], [0, 1, 0, 0], [0, 2, 0, 0], [1, 0, 0, 0], [2, 0, 0, 0], [3, 0, 0, 0],
     [0, 0, 0, 0, 0], [0, 0, 0, 0, 1], [0, 0, 0, 0, 2], [0, 0, 0, 1, 0], [0, 0, 0, 2, 0], [0, 0, 1, 0, 0],
     [0, 1, 0, 0, 0], [1, 0, 0, 0, 0],
     [0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 1], [0, 0, 0, 1, 0, 0]])


def verify_tree(verifier, paths, eos, remaining, counts, topk=0):
    """Greedy tree verification of a prefix-closed set of token paths that follow the known prefix.
    With topk > 0 also returns (input token, top-k ids of P) for every row fed to P."""
    order = sorted(paths, key=lambda p: (len(p), p))
    pending = tuple(verifier.pending)
    if not order and not pending:
        verifier.pending = [verifier.next_token]
        return (verifier.next_token,), 0, []
    base = verifier.cache.get_seq_length()
    indices = {path: len(pending) + i for i, path in enumerate(order)}
    ancestors = [list(range(i + 1)) for i in range(len(pending))]
    positions = list(range(base, base + len(pending)))
    for path in order:
        ancestors.append(list(range(len(pending))) + [indices[path[:i]] for i in range(1, len(path) + 1)])
        positions.append(base + len(pending) + len(path) - 1)
    rows = pending + tuple(path[-1] for path in order)
    logits = packed(verifier.model, verifier.cache, base, rows, positions, ancestors)
    predicted = logits.argmax(-1).tolist()
    keep = list(range(len(pending)))
    path, row = (), len(pending) - 1
    while len(path) < remaining:
        token = predicted[row] if row >= 0 else verifier.next_token
        path += (token,)
        if path not in indices:
            break
        row = indices[path]
        keep.append(row)
        if token in eos:
            break
    compact(verifier.cache, base, keep)
    accepted = len(keep) - len(pending)
    verifier.pending = list(path[accepted:])
    counts.update(rounds=1, accepted=accepted, tree_nodes=len(order))
    updates = list(zip(rows, logits.topk(topk, dim=-1).indices.tolist())) if topk else []
    return path, accepted, updates


def target_only(p, prompt, eos, limit, proposer):
    """Decode with P alone; `proposer.propose(context)` returns draft paths after the known prefix."""
    counts = Counter()
    sync()
    start = perf_counter()
    verifier = LiveTarget(p, list(prompt))
    sync()
    counts["prefill_ms"] = 1000 * (perf_counter() - start)
    proposer.start(list(prompt))
    tokens = []
    while len(tokens) < limit and (not tokens or tokens[-1] not in eos):
        before = perf_counter()
        known = list(prompt) + tokens
        head = ()
        if not verifier.pending:            # very first step: P's first token is already known
            head = (verifier.next_token,)
            known = known + [verifier.next_token]
        guesses = proposer.propose(known, limit - len(tokens) - len(head))
        paths = {head + g[:i] for g in guesses for i in range(1, len(g) + 1)}
        if head:
            paths.add(head)
        sync()
        drafted = perf_counter()
        path, accepted, updates = verify_tree(verifier, paths, eos, limit - len(tokens), counts,
                                              topk=getattr(proposer, "topk", 0))
        sync()
        verified = perf_counter()
        proposer.observe(list(path), updates)
        counts.update(draft_ms=1000 * (drafted - before), verify_ms=1000 * (verified - drafted),
                      draft_tokens=max((len(g) for g in guesses), default=0))
        tokens.extend(path)
    tokens = tokens[:limit]
    if any(t in eos for t in tokens):
        tokens = tokens[:next(i for i, t in enumerate(tokens) if t in eos) + 1]
    proposer.finish(tokens)
    sync()
    counts["wall_ms"] = 1000 * (perf_counter() - start)
    counts["draft_forwards"] = 0
    return dict(tokens=tokens, counts=dict(counts), rounds=[])


class SuffixProposer:
    """SuffixDecoding with the official SuffixDecodingCache (per-request prompt tree + global tree of
    earlier responses, kept for the whole run)."""

    def __init__(self, cache_class, seed_documents=(), depth=64, max_spec=64, factor=1.0, offset=0.0,
                 min_prob=.1, tree=True):
        self.cache = cache_class(max_tree_depth=depth)
        self.settings = dict(max_spec_tokens=max_spec, max_spec_factor=factor, max_spec_offset=offset,
                             min_token_prob=min_prob, use_tree_spec=tree)
        self.depth, self.count, self.history = depth, 0, []
        for i, doc in enumerate(seed_documents):
            self.cache.start_request(f"seed{i}", [])
            self.cache.add_active_response(f"seed{i}", list(doc))
            self.cache.stop_request(f"seed{i}")

    def start(self, prompt):
        self.count += 1
        self.req, self.prompt = f"req{self.count}", list(prompt)
        self.cache.start_request(self.req, list(prompt))

    def propose(self, context, remaining):
        draft = self.cache.speculate(self.req, list(context[-self.depth:]), **{
            **self.settings, "max_spec_tokens": max(1, min(self.settings["max_spec_tokens"], remaining))})
        paths = []
        for token, parent in zip(draft.token_ids, draft.parents, strict=True):
            paths.append((paths[parent] if parent >= 0 else ()) + (int(token),))
        return paths

    def observe(self, committed, updates):
        self.cache.add_active_response(self.req, list(committed))

    def finish(self, tokens):
        self.cache.stop_request(self.req)
        self.history.append((self.prompt, list(tokens)))

    def replay(self, history):
        """Rebuild the global tree after a resume from the prompts and outputs it has already seen."""
        for prompt, tokens in history:
            self.start(prompt)
            self.cache.add_active_response(self.req, list(tokens))
            self.finish(tokens)


class TokenRecyclingProposer:
    """Token Recycling: BFS over the adjacency matrix with the official 2.2.2 template."""
    topk = 8

    def __init__(self, vocab_size, template=TR_TEMPLATE):
        self.adj = np.zeros((vocab_size, 8), dtype=np.int64)
        self.template = [tuple(t) for t in template]

    def start(self, prompt):
        pass

    def propose(self, context, remaining):
        root = context[-1]
        tokens = {(): root}
        paths = []
        for slot in self.template:
            if len(slot) > remaining:
                continue
            parent = tokens[slot[:-1]]
            tokens[slot] = int(self.adj[parent, slot[-1]])
            paths.append(tuple(tokens[slot[:i]] for i in range(1, len(slot) + 1)))
        return paths

    def observe(self, committed, updates):
        for token, top in updates:
            self.adj[token] = top

    def finish(self, tokens):
        pass


class RestDatastore:
    """Suffix array over one token stream, searched like REST's DraftRetriever."""

    def __init__(self, tokens):
        self.data = np.asarray(tokens, dtype=np.int64)
        self.sa = suffix_array(self.data)
        self.first = self.data[self.sa]

    def match(self, query):
        lo, hi = np.searchsorted(self.first, query[0], "left"), np.searchsorted(self.first, query[0], "right")
        n = len(self.data)
        for j in range(1, len(query)):
            if lo >= hi:
                break
            idx = self.sa[lo:hi] + j
            col = np.where(idx < n, self.data[np.minimum(idx, n - 1)], -1)
            a, b = np.searchsorted(col, query[j], "left"), np.searchsorted(col, query[j], "right")
            lo, hi = lo + a, lo + b
        return self.sa[lo:hi]

    def search(self, query, k=5000, long=10, choices=64):
        starts = self.match(query)[:k]
        if not len(starts):
            return []
        n = len(self.data)
        idx = starts[:, None] + len(query) + np.arange(long)
        conts = np.where(idx < n, self.data[np.minimum(idx, n - 1)], -1)
        found = []                                    # (count, depth, row) for every distinct prefix
        for depth in range(1, long + 1):
            sub = conts[:, :depth]
            sub = sub[sub[:, -1] >= 0]
            if not len(sub):
                break
            rows, cnt = np.unique(sub, axis=0, return_counts=True)
            found += [(int(c), depth, r) for c, r in zip(cnt, rows)]
        found.sort(key=lambda x: (-x[0], x[1]))
        top = [tuple(int(t) for t in r) for _, _, r in found[:choices]]
        return cut_to_choices(top, choices)


def suffix_array(data):
    """Prefix-doubling suffix array (numpy); positions sorted lexicographically by suffix."""
    n = len(data)
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    _, rank = np.unique(data, return_inverse=True)
    rank = rank.astype(np.int64)
    k = 1
    while True:
        second = np.where(np.arange(n) + k < n, np.concatenate([rank[k:], np.zeros(k, np.int64)]) + 1, 0)
        order = np.lexsort((second, rank))
        key = rank[order] * (n + 2) + second[order]
        new = np.empty(n, dtype=np.int64)
        new[order] = np.concatenate([[0], np.cumsum(key[1:] != key[:-1])])
        rank = new
        if rank.max() == n - 1:
            return order
        k *= 2


def cut_to_choices(paths, choices):
    """REST's cut_to_choices: drop paths with the most distinct tokens until the total fits."""
    count = sorted(((len(set(p)), i) for i, p in enumerate(paths)), key=lambda x: -x[0])
    total = sum(c for c, _ in count)
    drop = set()
    for c, i in count:
        if total > choices:
            total -= c
            drop.add(i)
        else:
            break
    return [p for i, p in enumerate(paths) if i not in drop]


class RestProposer:
    def __init__(self, datastore, max_span=16, choices=64, fallback=100):
        self.store, self.spans, self.choices = datastore, list(range(2, max_span + 1))[::-1], choices
        self.fallback = fallback

    def start(self, prompt):
        pass

    def propose(self, context, remaining):
        for span in self.spans:
            if len(context) < span:
                continue
            paths = self.store.search(context[-span:], choices=self.choices)
            if paths:
                return [p[:remaining] for p in paths if p[:remaining]]
        return [(self.fallback,)]    # REST guesses token 100 when nothing is retrieved

    def observe(self, committed, updates):
        pass

    def finish(self, tokens):
        pass


def hf_generate(p, prompt, eos, limit, assistant=None, lookup=None):
    """Greedy Hugging Face generate with sampling and repetition penalty disabled."""
    from transformers import GenerationConfig

    config = GenerationConfig(do_sample=False, max_new_tokens=limit, eos_token_id=sorted(eos),
                              pad_token_id=sorted(eos)[0], repetition_penalty=1.0)
    kwargs = {}
    saved = None
    if assistant is not None:
        # Qwen2.5-1.5B and -7B share the tokenizer but pad the embedding to different sizes (151936 vs
        # 152064). HF would then switch to universal assisted decoding (re-tokenising text), so the
        # assistant reports the target's vocab size during the call; greedy candidates are token ids.
        saved = (assistant.generation_config, assistant.config.vocab_size)
        assistant.generation_config = GenerationConfig(
            do_sample=False, repetition_penalty=1.0, num_assistant_tokens=20,
            num_assistant_tokens_schedule="constant", assistant_confidence_threshold=.4)
        assistant.config.vocab_size = p.config.vocab_size
        kwargs["assistant_model"] = assistant
    if lookup is not None:
        config.prompt_lookup_num_tokens, config.max_matching_ngram_size = lookup, 2
    ids = torch.tensor([list(prompt)], device=p.device)
    sync()
    start = perf_counter()
    try:
        out = p.generate(ids, attention_mask=torch.ones_like(ids), generation_config=config, **kwargs)
    finally:
        if saved is not None:
            assistant.generation_config, assistant.config.vocab_size = saved
    sync()
    tokens = out[0, len(prompt):].tolist()[:limit]   # assisted/lookup steps may overshoot max_new_tokens
    if any(t in eos for t in tokens):
        tokens = tokens[:next(i for i, t in enumerate(tokens) if t in eos) + 1]
    return dict(tokens=tokens, counts=dict(wall_ms=1000 * (perf_counter() - start), rounds=0, draft_forwards=0),
                rounds=[])


def build_rest_tokens(tokenizer, revisions):
    """GSM8K train + MATH train solutions as chat turns, one token stream (REST datastore input)."""
    from datasets import get_dataset_config_names, load_dataset

    docs, sources = [], {}
    gsm = load_dataset("openai/gsm8k", "main", split="train", revision=revisions["openai/gsm8k"])
    docs += [(r["question"], r["answer"]) for r in gsm]
    sources["openai/gsm8k"] = dict(split="train", revision=revisions["openai/gsm8k"], rows=len(gsm))
    name = "EleutherAI/hendrycks_math"
    rows = 0
    revision = revisions[name]
    for config in sorted(get_dataset_config_names(name, revision=revision)):
        part = load_dataset(name, config, split="train", revision=revision)
        docs += [(r["problem"], r["solution"]) for r in part]
        rows += len(part)
    sources[name] = dict(split="train", revision=revision, rows=rows)
    stream = []
    for question, answer in docs:
        stream += tokenizer.apply_chat_template([{"role": "user", "content": question},
                                                 {"role": "assistant", "content": answer}], tokenize=True)
    return stream, sources
