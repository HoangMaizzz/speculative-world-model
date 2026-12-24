"""Second, plain implementation of the ReCALL policy (dicts, no caches), to check recall_replay.cpp call by call.
usage: check_recall.py INPUT.txt CALLS.jsonl WIDTH N_PROMPTS N_DOCS   (the C++ run must have used the same cut input)
Also `cut INPUT.txt OUT.txt N_PROMPTS N_DOCS` writes that cut input, and checks the gradient numerically."""
from collections import Counter, defaultdict
from heapq import heappop, heappush
import json
from math import exp, log, sqrt
import sys

L = 8


def parse(path):
    ids = iter(map(int, open(path).read().split()))
    def seq():
        return [next(ids) for _ in range(next(ids))]
    horizon, max_new = next(ids), next(ids)
    eos = set(seq())
    stores = [[[seq() for _ in range(next(ids))] for _ in "ab"] for _ in range(next(ids))]
    prompts = []
    for _ in range(next(ids)):
        pre, y = seq(), seq()
        rounds = [dict(offset=next(ids), accepted=next(ids), logged=next(ids), draft=seq(), emitted=seq()) for _ in range(next(ids))]
        prompts.append(dict(pre=pre, y=y, rounds=rounds))
    return horizon, max_new, eos, stores, prompts


class Memory:
    def __init__(self):
        self.count, self.when, self.now = defaultdict(Counter), defaultdict(dict), 0

    def append(self, left, ids):
        text, start = list(left) + list(ids), len(left)
        for i in range(start, len(text)):
            for n in range(1, min(L, i) + 1):
                self.now += 1
                key = tuple(text[i-n:i])
                self.count[key][text[i]] += 1
                self.when[key][text[i]] = self.now

    def lists(self, ctx):
        n = next((n for n in range(min(L, len(ctx)), 0, -1) if tuple(ctx[-n:]) in self.count), 0)
        out = []
        for m in range(n, max(0, n - 3), -1):
            key = tuple(ctx[-m:])
            c, w = self.count[key], self.when[key]
            total, distinct, latest = sum(c.values()), len(c), max(w, key=w.get)
            for t in sorted(c, key=lambda t: (-c[t], -w[t]))[:16 if m == n else 8]:
                out.append((m, t, [("p", 1.), ("s", log(c[t] / (total + distinct))), ("c", log(1 + c[t]))] + [("r", 1.)] * (t == latest)))
        return n, out


class Recall:
    def __init__(self, width, sources):
        self.width, self.S = width, sources
        self.w, self.G = {}, defaultdict(lambda: .1)

    def weight(self, k):
        if k not in self.w:
            kind = k[-1]
            self.w[k] = {"p": .15 * k[1], "s": .35, "r": .3}.get(kind, 0.) if len(k) == 3 else 0.
        return self.w[k]

    def node(self, ctx, memories):
        feats, none, seen = defaultdict(dict), [], defaultdict(set)
        for s, m in enumerate(memories):
            n, items = m.lists(ctx)
            none.append(("none", s, n, "z"))
            for length, token, fs in items:
                seen[token].add(s)
                for kind, value in fs:
                    feats[token][s, length, kind] = value
        for token, who in seen.items():
            if len(who) == 1:
                feats[token]["only", next(iter(who))] = 1.
        feats[None] = {k: 1. for k in none}
        score = {t: sum(self.weight(k) * v for k, v in f.items()) for t, f in feats.items()}
        top = max(score.values())
        z = sum(exp(v - top) for v in score.values())
        return feats, {t: exp(v - top) / z for t, v in score.items()}

    def tree(self, ctx, memories, depth):
        heap, out = [], {}
        def expand(path, mass):
            for t, p in self.node(ctx + list(path), memories)[1].items():
                if t is not None and mass * p >= 1e-4:
                    heappush(heap, (-mass * p, path + (t,)))
        if depth > 0:
            expand((), 1.)
        while heap and len(out) < self.width:
            neg, path = heappop(heap)
            out[path] = -neg
            if len(path) < depth and len(out) < self.width:
                expand(path, -neg)
        return out

    def loss(self, ctx, memories, labels):
        """summed log loss (without the vocabulary term) and its gradient"""
        total, grad, each, missed = 0., defaultdict(float), [], 0
        for i, label in enumerate(labels):
            feats, p = self.node(ctx + labels[:i], memories)
            right = label if label in p else None
            missed += right is None
            each.append(-log(p[right]))
            for t, f in feats.items():
                for k, v in f.items():
                    grad[k] += (p[t] - (t == right)) * v
        return sum(each), grad, each, missed

    def learn(self, grad, rate=.2):
        for k, g in grad.items():
            if g:
                self.G[k] += g * g
                self.w[k] = max(-10., min(10., self.weight(k) - rate * g / sqrt(self.G[k])))


def main(path, calls, width):
    horizon, max_new, eos, stores, prompts = parse(path)
    log_rows = [json.loads(x) for x in open(calls)]
    store, drafts, policy, at, worst, checked = Memory(), Memory(), Recall(int(width), 4), 0, 0., 0
    for part in stores[0]:
        for doc in part:
            store.append([], doc)
    for number, p in enumerate(prompts):
        full, history, rejected = list(p["pre"]), Memory(), Memory()
        history.append([], full)
        for index, r in enumerate(p["rounds"]):
            d, i = r["draft"], 0
            memories = [history, store, rejected, drafts]
            while i < len(d):
                ctx = full + d[:i]
                tree = policy.tree(ctx, memories, min(horizon, max_new - r["offset"]) - i - 1)
                j = i
                while j + 1 < len(d) and d[j] not in eos and tuple(d[i:j+1]) in tree:
                    j += 1
                labels = d[i:j+1]
                _, grad, each, missed = policy.loss(ctx, memories, labels)
                row = log_rows[at]
                assert (row["prompt"], row["round"], row["nodes"], row["missed"], len(row["losses"])) == (number, index, len(tree), missed, len(labels)), (at, row, len(tree))
                vocab = log(151936)
                got = [x - vocab * (y > vocab * .9 and abs(x - vocab - y2) < abs(x - y2)) for x, y, y2 in zip(row["losses"], row["losses"], each)]
                worst = max([worst, abs(sum(tree.values()) - row["mass"])] + [abs(a - b) for a, b in zip(got, each)])
                if at in (5, 200):      # gradient against central differences
                    for k in list(grad)[::7]:
                        base, h = policy.weight(k), 1e-5
                        policy.w[k] = base + h; up = policy.loss(ctx, memories, labels)[0]
                        policy.w[k] = base - h; down = policy.loss(ctx, memories, labels)[0]
                        policy.w[k] = base
                        assert abs((up - down) / (2 * h) - grad[k]) < 1e-4, (k, grad[k], (up - down) / (2 * h))
                        checked += 1
                policy.learn(grad)
                at, i = at + 1, j + 1
            tail = d[r["accepted"]+1:]
            tail = tail[:next((n for n, t in enumerate(tail) if t in eos), len(tail))]
            if tail:
                rejected.append((full + d[:r["accepted"]+1])[-L:], tail)
            drafts.append(full[-L:], d)
            history.append(full[-L:], r["emitted"])
            full += r["emitted"]
        store.append([], p["y"])
    assert at == len(log_rows)
    print(f"{at} calls identical (nodes, stops, misses); largest difference in mass or loss {worst:.2e}; {checked} gradient entries checked")


def cut(path, out, prompts, docs):
    horizon, max_new, eos, stores, rows = parse(path)
    s = lambda ids: " ".join(map(str, [len(ids), *ids]))
    lines = [f"{horizon} {max_new}", s(sorted(eos)), "1"]
    for part in stores[0]:
        part = part[:int(docs)]
        lines += [str(len(part)), *map(s, part)]
    rows = rows[:int(prompts)]
    lines.append(str(len(rows)))
    for p in rows:
        lines += [s(p["pre"]), s(p["y"]), str(len(p["rounds"]))]
        lines += [f"{r['offset']} {r['accepted']} {r['logged']} {s(r['draft'])} {s(r['emitted'])}" for r in p["rounds"]]
    open(out, "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    cut(*sys.argv[2:]) if sys.argv[1] == "cut" else main(*sys.argv[1:4])
