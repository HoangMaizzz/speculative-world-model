"""Greedy retrieval packets, frozen alignment features and packed 7B verification."""
from collections import Counter, defaultdict
from heapq import heappop, heappush
from time import perf_counter
from pathlib import Path
import sys

import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from suffix_lab.decoding.cached_target import CachedTarget
from suffix_lab.decoding.retrieval import decode, tree
from suffix_lab.decoding.tokens import longest_prefix
from suffix_lab.decoding.verifier import LiveTarget, ids_tensor
from suffix_lab.memory.index import Index


SELECTORS = ("Q", "Q+raw+alignedP")
COLUMNS = (slice(0, 12), slice(None))


def pointers(query, left, suffix, position):
    text = left + suffix
    row = [0] * (len(text) + 1)
    for i, token in enumerate(query, 1):
        update = [i]
        for j, other in enumerate(text):
            update.append(min(row[j] + (token != other), row[j + 1] + 1, update[-1] + 1))
        row = update
    start = len(left)
    options = [
        (row[start + j], -longest_prefix(query[::-1], text[max(0, start + j - 5):start + j][::-1]),
         abs(position - j), j)
        for j in range(len(suffix))
    ]
    chosen = sorted(options)[:3]
    if position < len(options) and options[position] not in chosen:
        chosen.append(options[position])
    return chosen


def candidates(prefix, draft, q_ids, q_lp, entropy, previous, offset, eos, aligned):
    reject, left, suffix, probabilities = previous
    features, keys = [], []
    for position, token in enumerate(draft):
        ids = q_ids[position]
        lp = q_lp[position].astype(float)
        if ids[0] != token:
            continue
        survival = float(np.sum(q_lp[:position, 0].astype(float)))
        if aligned:
            query = (prefix + draft[:position])[-5:]
            matches = pointers(query, left, suffix, position)
        for rank, other in enumerate(ids[1:4], 2):
            other = int(other)
            if other in eos:
                continue
            row = [
                position, rank, lp[rank - 1], lp[0], lp[0] - lp[rank - 1],
                lp[0] - lp[1], survival, float(entropy[position]), reject,
                len(suffix), offset, other == prefix[-1],
            ]
            if aligned:
                found = [j for j, value in enumerate(suffix) if value == other]
                row += [
                    len(found), min((abs(position - j) for j in found), default=65),
                    max((longest_prefix(query[::-1], (left + suffix[:j])[-5:][::-1])
                         for j in found), default=0),
                    int(any(suffix[j] == other for _, _, _, j in matches)),
                ]
                values = []
                for edit, neg, distance, j in matches:
                    prob = probabilities[j].get(other, 0.)
                    values.append((prob, prob / ((1 + edit) * (1 + .12 * distance)), edit, -neg, distance))
                if values:
                    best = max(values, key=lambda item: item[1])
                    row += [best[0], best[1], sum(item[1] for item in values), *best[2:]]
                else:
                    row += [0., 0., 0., 6., 0., 65.]
            features.append(row)
            keys.append((position, other))
    width = 22 if aligned else 12
    return np.asarray(features, dtype=np.float32).reshape(-1, width), keys


def generate(model, cache, last, count, eos, collect=0):
    tokens, logits = [], []
    for _ in range(count):
        row = model(ids_tensor(model, [last]), past_key_values=cache, use_cache=True,
                    logits_to_keep=1).logits[0, -1]
        last = int(row.argmax())
        tokens.append(last)
        if len(tokens) <= collect:
            logits.append(row)
        if last in eos:
            break
    return tokens, logits


def select(rows, model, prefix, draft, previous, offset, eos, aligned, always):
    logits = torch.stack(rows).float()
    logp = logits.log_softmax(dim=-1)
    top_lp, top_ids = logp.topk(4, dim=-1)
    entropy = -(logp.exp() * logp).sum(dim=-1)
    features, keys = candidates(prefix, draft, top_ids.cpu().numpy(), top_lp.cpu().numpy(),
                                entropy.cpu().numpy(), previous, offset, eos, aligned)
    if not keys:
        return None
    column = COLUMNS[int(aligned)]
    scores = model["classifier"].predict_proba(features[:, column])[:, 1]
    best = int(scores.argmax())
    if not always and scores[best] < model["threshold"]:
        return None
    position, token = keys[best]
    return position, token, float(scores[best])
