
"""Items 6, 7 and T4 of the offline plan: replay of Q packets with any tree policy (production, calibrated, Q-confidence
cells, Q-informed root ceiling, staged chains) on the archived Q drafts. Same sources and packet rule as rv3lib."""
import sys, json, time
from collections import Counter, deque
from dataclasses import replace
from heapq import heappush, heappop
import numpy as np
C = "/root/claude-science-work/claude-042486f3/.cache"
sys.path.insert(0, C); sys.path.insert(0, "/home/claude/speculative-world-model/scripts")
import b1lib as L, rv3lib as R3
from retrieval_tree_policy import TreePolicy, edge_weights
import rank_calibration as RC
S32 = R3.S; S64 = replace(S32, width=64)
MARGIN_BINS = (0.5, 2.0)

def qtop(name, data):
    """Q's teacher-forced top-8 along target_ar's output (placement run only): ids[k], logprobs[k] = Q's distribution for y[k]."""
    if name != "qwen_math": return None
    run = R3.RUNS[name][0]; out = []
    for i, ex in enumerate(data):
        a = json.load(open(f"{run}/rows/{i:03d}.json"))
        q = a.get("annotation", {}).get("q_top8"); ref = a["runs"]["target_ar"]["tokens"]
        out.append(None if q is None or tuple(ref) != ex["y"] else q)
    return out

def mbin(lp):
    m = lp[0] - lp[1]
    return 0 if m < MARGIN_BINS[0] else (1 if m < MARGIN_BINS[1] else 2)

class ConfCalibrator(RC.BucketCalibrator):
    """Bucket table with one more cell: Q's confidence bin c (0-2, 3 = unknown), set by the replay before each build."""
    def __init__(self, smoothing=RC.SMOOTHING):
        super().__init__(smoothing); self.tables = [{} for _ in range(5)]; self.c = 3
    def _lv(self, f, depth):
        d = min(depth, 3); c = self.c
        return ((f[0], f[1]), (f[0], f[1], d), (f[0], f[1], d, c), (f[0], f[1], d, c, f[2], f[3]), (f[0], f[1], d, c, f[2], f[3], f[4]))
    def score(self, share, f, depth):
        p, m = share, self.smoothing
        for table, key in zip(self.tables, self._lv(f, depth)):
            cell = table.get(key)
            if cell is not None: p = (cell[0] + m * p) / (cell[1] + m)
        return p
    def update(self, f, depth, hit):
        self.labels += 1
        for table, key in zip(self.tables, self._lv(f, depth)):
            cell = table.get(key)
            if cell is None: table[key] = [hit, 1]
            else: cell[0] += hit; cell[1] += 1

class QRootPolicy:
    """Ceiling, not deployable without a Q call: production tree, but the root candidates (which already come from
    retrieval) are re-ranked by Q's true probability for the next token when it is known; deeper nodes unchanged."""
    def __init__(self, settings): self.s = settings; self.qdist = None
    def build(self, ctx, sources, depth, cache_size, stats):
        s, heap, ranked = self.s, [], []
        def expand(path, mass):
            w = edge_weights((ctx + path)[-8:], sources, s); k = s.children if path else s.root_children
            if not path and self.qdist is not None:
                top = dict(w.most_common(k)); den = sum(top.values()) or 1.
                w = Counter({t: (x / den) * 0.05 + self.qdist.get(t, 0.) for t, x in top.items()})
            den = w.total()
            for tok, x in w.most_common(k):
                if x > 0: heappush(heap, (-mass * x / den, path + (tok,)))
        if depth: expand((), 1.)
        while heap and len(ranked) < s.width:
            neg, path = heappop(heap); ranked.append(path)
            if len(path) < depth and len(ranked) < s.width: expand(path, -neg * .85)
        return ranked

class StagedPolicy:
    """Staged-SD-like shape (T4): wide at the root, narrow below: children per depth (root, 1, 2, 3+) = (6, 3, 2, 1)."""
    def __init__(self, settings, fan=(6, 3, 2, 1)): self.s, self.fan = settings, fan
    def build(self, ctx, sources, depth, cache_size, stats):
        s, heap, ranked = self.s, [], []
        def expand(path, mass):
            w = edge_weights((ctx + path)[-8:], sources, s); k = self.fan[min(len(path), len(self.fan) - 1)]
            den = w.total()
            for tok, x in w.most_common(k):
                if x > 0: heappush(heap, (-mass * x / den, path + (tok,)))
        if depth: expand((), 1.)
        while heap and len(ranked) < s.width:
            neg, path = heappop(heap); ranked.append(path)
            if len(path) < depth and len(ranked) < s.width: expand(path, -neg * .85)
        return ranked

def make(kind, width):
    s = S32 if width == 32 else S64
    if kind == "prod": return TreePolicy(s)
    if kind == "bucket": return RC.CalibratedPolicy(s, RC.BucketCalibrator())
    if kind in ("conf_lag", "conf_lead"): return RC.CalibratedPolicy(s, ConfCalibrator())
    if kind == "qroot": return QRootPolicy(s)
    if kind == "staged": return StagedPolicy(s)
    raise ValueError(kind)

def replay(name, kind, width=32):
    man, seeds, docs, data = R3.setup(name)
    Q = qtop(name, data) if kind in ("conf_lag", "conf_lead", "qroot") else None
    eos = set(man["eos"]); limit = man["draft_length"]; pol = make(kind, width)
    bank = L.Index()
    for d in list(seeds) + list(docs): bank.append((), d)
    per, ms, stats = [], 0., Counter()
    for ri, ex in enumerate(data):
        pre, y = ex["pre"], ex["y"]; hist = L.Index(); hist.append((), pre); recent = deque(maxlen=4); n = 0
        q = Q[ri] if Q else None
        for rd in ex["rounds"]:
            t, draft = rd["offset"], tuple(rd["draft"]); horizon = min(limit, man["max_new"] - t); prefix = pre + y[:t]
            src = [(hist, 1.0), (bank, 0.75)]
            for age, (ctx, tail) in enumerate(reversed(recent)):
                ix = L.Index(); ix.append(ctx, tail); src.append((ix, 1.5 * 0.75 ** age))
            i = 0
            while i < len(draft):
                on_y = q is not None and draft[:i] == y[t:t + i]
                if kind in ("conf_lag", "conf_lead"):
                    k = t + i - 1 if kind == "conf_lag" else t + i
                    pol.calibrator.c = mbin(q["logprobs"][k]) if on_y and 0 <= k < len(q["logprobs"]) else 3
                if kind == "qroot":
                    k = t + i
                    pol.qdist = ({tok: float(np.exp(lp)) for tok, lp in zip(q["ids"][k], q["logprobs"][k])}
                                 if on_y and k < len(q["ids"]) else None)
                depth = horizon - i - 1; c0 = time.perf_counter()
                paths = set(pol.build((prefix + draft[:i])[-8:], src, depth, len(prefix) + i - 1, stats))
                j = i
                while j + 1 < len(draft) and draft[j] not in eos and draft[i:j + 1] in paths: j += 1
                if hasattr(pol, "learn"): pol.learn(draft[i:j + 1], eos)
                ms += (time.perf_counter() - c0) * 1000; n += 1; i = j + 1
            hist.append(prefix[-4:], rd["emitted"]); suf = L.mr.rejected_suffix(pre, y, rd, eos)
            if suf[1]: recent.append(suf)
        bank.append((), y); per.append(n)
    out = dict(name=name, kind=kind, width=width, total=sum(per), per_prompt=per, ms_per_call=ms / max(sum(per), 1),
               tokens=sum(len(e["y"]) for e in data))
    json.dump(out, open(f"{C}/item67_{name}_{kind}_w{width}.json", "w"))
    print(name, kind, width, out["total"], f"{out['ms_per_call']:.3f} ms/call", flush=True)
    return out
