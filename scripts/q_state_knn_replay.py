"""Offline replay of a drafter-state-keyed lookahead memory on top of the W32 + Soft Backoff tree.

Input: q_states_results.zip from collect_q_states.py (drafts, committed tokens and the drafter's
final hidden state for every draft token). Q is greedy, so the number of Q packets a round needs is
fixed by which nodes the packed tree holds: a packet ends at the first draft token absent from it.
The replay rebuilds the baseline tree exactly as the frontier drafting path does and counts packets
with and without extra memory nodes.

Memory: every committed Q token adds a key (its projected hidden state) and a value (the token and
the next L committed tokens), inserted only once those L tokens are committed. Before a packet that
starts at draft position j > 0 the newest known state is the row that produced d[j-1], the token
fed as the packet root. Its nearest neighbours that produced the same token propose their committed
continuations as guesses for d[j], d[j+1], ...; the best M of these trie nodes join the packet."""

import argparse
from collections import Counter, deque
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from benchmark_online_corpus import load_data
from benchmark_retrieval_tree_100 import seed_index
from retrieval_alignment_core import Index, longest_prefix
from retrieval_tree_policy import ARMS as TREE_ARMS, TreePolicy

WIDTH, DRAFT = 32, 16
C_FWD, C_NODE, C_VERIFY = 33.3, .049, 89.4   # T4x2 cost model fitted on the W32 benchmark


class Memory:
    def __init__(self, dim, proj, seed=0, capacity=1 << 17):
        rng = np.random.default_rng(seed)
        self.proj = (rng.standard_normal((dim, proj)) / np.sqrt(proj)).astype(np.float32)
        self.keys = np.zeros((capacity, proj), np.float32)
        self.tokens = np.zeros(capacity, np.int64)
        self.values = []
        self.n = 0

    def embed(self, rows):
        z = np.asarray(rows, np.float32) @ self.proj
        return z / np.maximum(np.linalg.norm(z, axis=-1, keepdims=True), 1e-6)

    def add(self, key, token, continuation):
        if self.n == len(self.keys):
            self.keys = np.concatenate([self.keys, np.zeros_like(self.keys)])
            self.tokens = np.concatenate([self.tokens, np.zeros_like(self.tokens)])
        self.keys[self.n], self.tokens[self.n] = key, token
        self.values.append(tuple(continuation))
        self.n += 1

    def propose(self, key, token, k, min_cos, budget):
        if not self.n or budget <= 0:
            return set()
        same = np.flatnonzero(self.tokens[:self.n] == token)
        if not len(same):
            return set()
        sims = self.keys[same] @ key
        order = np.argsort(-sims)[:k]
        weight = Counter()
        for i in order:
            if sims[i] < min_cos:
                break
            chain = self.values[same[i]]
            for d in range(1, len(chain) + 1):
                weight[chain[:d]] += float(sims[i])
        chosen = set()
        for path, _ in sorted(weight.items(), key=lambda kv: (-kv[1], len(kv[0]))):
            if path[:-1] and path[:-1] not in chosen:
                continue
            chosen.add(path)
            if len(chosen) == budget:
                break
        return chosen


def rounds_with_sources(rows, data):
    """Yield per round the live sources exactly as frontier_e2e_core.run builds them (no feedback)."""
    corpus = seed_index(Index, data)
    for pi, row in enumerate(rows):
        prompt = tuple(row["prompt_tokens"])
        eos = set(data["eos"])
        history, recent = Index(), deque(maxlen=4)
        history.append((), prompt)
        prefix = prompt
        for r, step in enumerate(row["rounds"]):
            sources = [(history, 1.), (corpus, .75)]
            sources.extend((idx, 1.5*.75**age) for age, idx in enumerate(reversed(recent)))
            draft, emitted = tuple(step["draft"]), tuple(step["emitted"])
            yield pi, r, prefix, draft, emitted, sources, eos
            common = longest_prefix(draft, emitted)
            if common < min(len(draft), len(emitted)):
                suffix = []
                for token in draft[common+1:]:
                    if token in eos:
                        break
                    suffix.append(token)
                if suffix:
                    index = Index()
                    index.append((prefix + draft[:common+1])[-4:], suffix)
                    recent.append(index)
            history.append(prefix[-4:], emitted)
            prefix += emitted
        corpus.append([], row["tokens"])


def replay(rows, states, data, configs, proj=128, chain=8, max_new=256):
    policy = TreePolicy(TREE_ARMS["w32_backoff"])
    dim = states[0].shape[1]
    memories = {cfg: Memory(dim, proj) for cfg in configs}
    totals = {cfg: Counter() for cfg in [None, *configs]}
    pending, outs, keys = [], [], []
    for pi, r, prefix, draft, emitted, sources, eos in rounds_with_sources(rows, data):
        if r == 0:
            row = rows[pi]
            out = list(row["tokens"])
            starts = np.cumsum([0] + [len(s["emitted"]) for s in row["rounds"]])
            rowstart = np.cumsum([0] + [len(s["draft"]) for s in row["rounds"]])
            emb = memories[configs[0]].embed(states[pi]) if configs else None
            pending = []
        offset = rows[pi]["rounds"][r]["offset"]
        horizon = min(DRAFT, max_new - offset)
        common = longest_prefix(draft, emitted)
        base = int(rowstart[r])
        trees = {}
        for cfg in [None, *configs]:
            j, packets, nodes = 0, 0, 0
            while j < len(draft):
                if j not in trees:   # the baseline tree at a draft position does not depend on the memory
                    trees[j] = set(policy.build((prefix + draft[:j])[-8:], sources, horizon - j - 1,
                                                len(prefix) + j - 1, Counter())[:WIDTH])
                paths = trees[j]
                if cfg is not None and j > 0:
                    k, min_cos, budget = cfg
                    paths = paths | memories[cfg].propose(emb[base + j - 1], draft[j - 1], k, min_cos, budget)
                k_ = j
                while k_ < len(draft) - 1 and draft[k_] not in eos and draft[j:k_ + 1] in paths:
                    k_ += 1
                packets += 1
                nodes += len(paths)
                j = k_ + 1
            totals[cfg].update(packets=packets, nodes=nodes, rounds=1, committed=len(emitted))
        # memory insertion: committed Q tokens of this round, once `chain` later tokens are committed
        committed_end = int(starts[r]) + len(emitted)
        for t in range(min(common, len(emitted))):
            pending.append((base + t, draft[t], int(starts[r]) + t))
        still = []
        last_round = r == len(rows[pi]["rounds"]) - 1
        for state_row, token, pos in pending:
            if pos + 1 + chain <= committed_end or last_round:
                cont = out[pos + 1: min(pos + 1 + chain, committed_end)]
                if cont:
                    for cfg in configs:
                        memories[cfg].add(emb[state_row], token, cont)
            else:
                still.append((state_row, token, pos))
        pending = still
    return totals


def report(totals, logged):
    base = totals[None]
    cost = lambda c: C_FWD*c["packets"] + C_NODE*c["nodes"] + C_VERIFY*c["rounds"]
    lines = [dict(config="w32_backoff tree (replayed)", packets=base["packets"], logged_packets=logged,
                  nodes=base["nodes"], speedup_model=1.0)]
    for cfg, c in totals.items():
        if cfg is None:
            continue
        k, min_cos, budget = cfg
        lines.append(dict(config=f"memory k={k} cos>={min_cos} extra<={budget}", packets=c["packets"],
                          packet_change=c["packets"]/base["packets"]-1, nodes=c["nodes"],
                          speedup_model=cost(base)/cost(c)))
    return lines


def load_states(path):
    with ZipFile(path) as zf:
        manifest = json.load(zf.open("manifest.json"))
        n = len([n for n in zf.namelist() if n.startswith("rows/")])
        rows = [json.load(zf.open(f"rows/{i:03d}.json")) for i in range(n)]
        states = [np.load(io.BytesIO(zf.read(f"states/{i:03d}.npy"))) for i in range(n)]
    return manifest, rows, states


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--states", required=True, type=Path)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--proj", type=int, default=128)
    parser.add_argument("--chain", type=int, default=8)
    parser.add_argument("--k", type=int, nargs="+", default=[8])
    parser.add_argument("--min-cos", type=float, nargs="+", default=[.5, .7, .85])
    parser.add_argument("--extra", type=int, nargs="+", default=[4, 8])
    args = parser.parse_args()
    data = load_data(args.input)
    manifest, rows, states = load_states(args.states)
    configs = [(k, c, e) for k in args.k for c in args.min_cos for e in args.extra]
    totals = replay(rows, states, data, configs, args.proj, args.chain, manifest["max_new"])
    logged = sum(row["counts"].get("draft_forwards", 0) for row in rows)
    lines = report(totals, logged)
    for line in lines:
        print(json.dumps(line), flush=True)
    if args.output:
        args.output.write_text(json.dumps(dict(manifest_revision=manifest["revision"], lines=lines), indent=2))


if __name__ == "__main__":
    main()
