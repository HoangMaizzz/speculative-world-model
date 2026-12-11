"""Offline replay of a drafter-state-keyed lookahead memory on top of the W32 + Soft Backoff tree.

Input: q_states_results.zip from collect_q_states.py (drafts, committed tokens and the drafter's
final hidden state for every draft token). Q is greedy, so the number of Q packets a round needs is
fixed by which nodes the packed tree holds: a packet ends at the first draft token absent from it.
The replay checks its baseline packet counts against the live trace and compares kNN with simple
same-token recency. Memory nodes take slots from the retrieval tree under the same W32 cap.

Memory: every committed Q token adds a key (its projected hidden state) and a value (the token and
the next L committed tokens), inserted only once those tokens are committed. Before a packet that
starts at draft position j > 0 the newest known state is the row that produced d[j-1], the token
fed as the packet root. Its nearest neighbours that produced the same token propose their committed
continuations as guesses for d[j], d[j+1], ...; the best M of these trie nodes join the packet."""

import argparse
from collections import Counter, defaultdict, deque
import io
import json
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from threadpoolctl import threadpool_limits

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
        self.by_token = defaultdict(list)
        self.values = []
        self.n = 0

    def embed(self, rows):
        z = np.asarray(rows, np.float32) @ self.proj
        return z / np.maximum(np.linalg.norm(z, axis=-1, keepdims=True), 1e-6)

    def add(self, key, token, continuation):
        if self.n == len(self.keys):
            self.keys = np.concatenate([self.keys, np.zeros_like(self.keys)])
        self.keys[self.n] = key
        self.by_token[token].append(self.n)
        self.values.append(tuple(continuation))
        self.n += 1

    def propose(self, key, token, method, k, min_cos, budget, depth):
        same = self.by_token.get(token)
        if not same or budget <= 0 or depth <= 0:
            return set()
        if method == "recency":
            neighbors = [(i, 1 / (rank + 1)) for rank, i in enumerate(reversed(same[-k:]))]
        else:
            sims = self.keys[same] @ key
            order = np.argsort(-sims)[:k]
            neighbors = [(same[i], float(sims[i])) for i in order if sims[i] >= min_cos and sims[i] > 0]
        weight = Counter()
        for index, score in neighbors:
            chain = self.values[index]
            for d in range(1, min(len(chain), depth) + 1):
                weight[chain[:d]] += score
        chosen = set()
        for path, _ in sorted(weight.items(), key=lambda kv: (-kv[1], len(kv[0]))):
            if path[:-1] and path[:-1] not in chosen:
                continue
            chosen.add(path)
            if len(chosen) == budget:
                break
        return chosen


def merge_paths(ranked, memory, width=WIDTH):
    paths = set(memory)
    for path in ranked:
        if len(paths) >= width:
            break
        paths.add(path)
    return paths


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
    memory = Memory(dim, proj) if configs else None
    totals = {cfg: Counter() for cfg in [None, *configs]}
    for pi, r, prefix, draft, emitted, sources, eos in rounds_with_sources(rows, data):
        if r == 0:
            row = rows[pi]
            out = list(row["tokens"])
            starts = np.cumsum([0] + [len(s["emitted"]) for s in row["rounds"]])
            rowstart = np.cumsum([0] + [len(s["draft"]) for s in row["rounds"]])
            emb = memory.embed(states[pi]) if memory is not None else None
            pending = []
            replayed = 0
        step = rows[pi]["rounds"][r]
        offset = step["offset"]
        horizon = min(DRAFT, max_new - offset)
        common = longest_prefix(draft, emitted)
        base = int(rowstart[r])
        trees = {}
        for cfg in [None, *configs]:
            j, packets, nodes, lookup_ms = 0, 0, 0, 0.
            while j < len(draft):
                if j not in trees:   # the baseline tree at a draft position does not depend on the memory
                    ranked = policy.build((prefix + draft[:j])[-8:], sources, horizon - j - 1,
                                          len(prefix) + j - 1, Counter())
                    trees[j] = ranked, set(ranked)
                ranked, paths = trees[j]
                if cfg is not None and j > 0:
                    started = perf_counter()
                    method, k, min_cos, budget = cfg
                    extra = memory.propose(emb[base + j - 1], draft[j - 1], method, k, min_cos,
                                           budget, horizon - j - 1)
                    if extra:
                        paths = merge_paths(ranked, extra)
                    lookup_ms += (perf_counter() - started) * 1000
                k_ = j
                while k_ < len(draft) - 1 and draft[k_] not in eos and draft[j:k_ + 1] in paths:
                    k_ += 1
                packets += 1
                nodes += len(paths)
                j = k_ + 1
            if cfg is None:
                if step.get("q_packets", packets) != packets:
                    raise ValueError(f"{row['id']} round {r}: replayed {packets} Q packets, expected {step['q_packets']}")
                replayed += packets
            totals[cfg].update(packets=packets, nodes=nodes, rounds=1, committed=len(emitted),
                               lookup_ms=lookup_ms)
        # memory insertion: committed Q tokens of this round, once `chain` later tokens are committed
        committed_end = int(starts[r]) + len(emitted)
        last_round = r == len(row["rounds"]) - 1
        if last_round and replayed != row["counts"]["draft_forwards"]:
            raise ValueError(f"{row['id']}: replayed {replayed} Q packets, expected {row['counts']['draft_forwards']}")
        if memory is None:
            continue
        for t in range(min(common, len(emitted))):
            pending.append((base + t, draft[t], int(starts[r]) + t))
        still = []
        for state_row, token, pos in pending:
            if pos + 1 + chain <= committed_end or last_round:
                cont = out[pos + 1: min(pos + 1 + chain, committed_end)]
                if cont:
                    memory.add(emb[state_row], token, cont)
            else:
                still.append((state_row, token, pos))
        pending = still
    return totals


def report(totals, logged):
    base = totals[None]
    cost = lambda c: C_FWD*c["packets"] + C_NODE*c["nodes"] + C_VERIFY*c["rounds"]
    lines = [dict(config="fuse_only W32 tree (replayed)", packets=base["packets"], logged_packets=logged,
                  nodes=base["nodes"], speedup_model=1.0, speedup_model_with_lookup=1.0)]
    for cfg, c in totals.items():
        if cfg is None:
            continue
        method, k, min_cos, budget = cfg
        threshold = f" cos>={min_cos}" if method == "knn" else ""
        lines.append(dict(config=f"{method} k={k}{threshold} reserved<={budget}", packets=c["packets"],
                          packet_change=c["packets"]/base["packets"]-1, nodes=c["nodes"],
                          lookup_ms=c["lookup_ms"], speedup_model=cost(base)/cost(c),
                          speedup_model_with_lookup=cost(base)/(cost(c) + c["lookup_ms"])))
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
    if manifest["arm"] != "fuse_only":
        parser.error("Use a fuse_only collection to replay the matching W32 baseline")
    if min(args.k) < 1 or not all(1 <= e <= WIDTH for e in args.extra) or min(args.proj, args.chain) < 1:
        parser.error("Use positive projection, chain, k and node budgets within W32")
    configs = [("knn", k, c, e) for k in args.k for c in args.min_cos for e in args.extra]
    configs += [("recency", k, 0., e) for k in args.k for e in args.extra]
    with threadpool_limits(limits=2):
        totals = replay(rows, states, data, configs, args.proj, args.chain, manifest["max_new"])
    logged = sum(row["counts"].get("draft_forwards", 0) for row in rows)
    lines = report(totals, logged)
    for line in lines:
        print(json.dumps(line), flush=True)
    if args.output:
        args.output.write_text(json.dumps(dict(manifest_revision=manifest["revision"], prompts=len(rows),
            width=WIDTH, projection=args.proj, chain=args.chain, offsets=manifest.get("per_domain_offset", 0),
            wall_time_measured=False, model_ms=dict(q_packet=C_FWD, q_node=C_NODE, p_call=C_VERIFY),
            lines=lines), indent=2))


if __name__ == "__main__":
    main()
