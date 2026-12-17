"""Retrieval memory as extra verifier branches on EAGLE-3's draft tree (task 5: EAGLE-3 on T4 before GB10).

Why not inside the head. W32 checks retrieved candidates inside the drafter's own forward: the drafter is a language
model whose inputs are tokens only, so many candidate tokens can be checked in one forward and the draft (Q's greedy
chain) cannot change. EAGLE-3's head is not like that: at every depth its input is the hidden state it produced one
step earlier (cnets.Model.topK_genrate: input_hidden = out_hidden[:, out_ids]), so a retrieved token two steps ahead has
no input until the step before it has run. Memory cannot save head forwards without changing the draft; the head always
runs depth + 1 forwards per round. The only exact place left for memory is the verifier: a retrieved continuation is
added to EAGLE-3's tree as one more branch from the root, the target checks it in the same forward, and greedy
verification keeps the output equal to the target's greedy output. This is a different placement (REST-like) and is
reported as such.

Torch-only, no EAGLE import: append_chain edits the four tensors that EAGLE-3's topK_genrate returns.
"""

from collections import Counter, defaultdict

import torch


class NgramMemory:
    """Counts of the next token after every 1..max_n-gram of the documents added."""

    def __init__(self, max_n=4):
        self.max_n = max_n
        self.tables = [None] + [defaultdict(Counter) for _ in range(max_n)]

    def add(self, tokens, start=0):
        """Index every position i >= max(start, 1) of `tokens` as the continuation of the n tokens before it."""
        tokens = list(tokens)
        for i in range(max(start, 1), len(tokens)):
            nxt = tokens[i]
            for n in range(1, self.max_n + 1):
                if i - n < 0:
                    break
                self.tables[n][tuple(tokens[i - n:i])][nxt] += 1

    def top(self, context):
        """(n, {token: probability}) at the longest key with a hit, or (0, {})."""
        for n in range(min(self.max_n, len(context)), 0, -1):
            found = self.tables[n].get(tuple(context[-n:]))
            if found:
                total = sum(found.values())
                return n, {t: c / total for t, c in found.items()}
        return 0, {}


def retrieve_chain(sources, context, length, min_n=2):
    """Greedy continuation of `context`: at each step the longest key with a hit in any source decides, and among the
    sources that hit at that length the token with the highest weighted probability wins (ties: smaller token id).
    Stops when no source hits with a key of at least `min_n` tokens."""
    ctx, out = list(context), []
    for _ in range(length):
        best_n, scores = 0, Counter()
        for memory, weight in sources:
            n, probs = memory.top(ctx)
            if n > best_n:
                best_n, scores = n, Counter({t: weight * p for t, p in probs.items()})
            elif n == best_n and n > 0:
                scores.update({t: weight * p for t, p in probs.items()})
        if best_n < min_n or not scores:
            break
        token = min(scores.items(), key=lambda kv: (-kv[1], kv[0]))[0]
        out.append(token)
        ctx.append(token)
    return out


def append_chain(draft_tokens, retrieve_indices, tree_mask, tree_position_ids, chain):
    """Add `chain` as one more branch from the root of an EAGLE-3 draft tree.

    draft_tokens (1, N) with the root at 0; retrieve_indices (L, D), rows of node indices per leaf path padded with -1;
    tree_mask (1, 1, N, N), 1 where a node sees another; tree_position_ids (N,) depth of each node.
    Returns the four tensors with the chain as nodes N .. N+m-1 (depths 1..m, each seeing the root and the chain nodes
    before it) and as path row L, and L itself (None when the chain is empty)."""
    m = len(chain)
    if m == 0:
        return draft_tokens, retrieve_indices, tree_mask, tree_position_ids, None
    n = draft_tokens.shape[1]
    draft = torch.cat([draft_tokens, torch.tensor([chain], dtype=draft_tokens.dtype, device=draft_tokens.device)], 1)
    mask = torch.zeros(1, 1, n + m, n + m, dtype=tree_mask.dtype, device=tree_mask.device)
    mask[..., :n, :n] = tree_mask
    for j in range(m):
        mask[0, 0, n + j, 0] = 1
        mask[0, 0, n + j, n:n + j + 1] = 1
    positions = torch.cat([tree_position_ids, torch.arange(1, m + 1, dtype=tree_position_ids.dtype,
                                                           device=tree_position_ids.device)])
    rows, depth = retrieve_indices.shape
    indices = torch.full((rows + 1, max(depth, m + 1)), -1, dtype=retrieve_indices.dtype,
                         device=retrieve_indices.device)
    indices[:rows, :depth] = retrieve_indices
    indices[rows, 0] = 0
    indices[rows, 1:m + 1] = torch.arange(n, n + m, dtype=retrieve_indices.dtype, device=retrieve_indices.device)
    return draft, indices, mask, positions, rows
