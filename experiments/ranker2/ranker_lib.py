"""Tree-ranker variants for P81 (docs/MEMORY_E2E_PREDICTIONS.vi.md): replay of Q packets on the archived Q drafts, as
redo_lib6.replay, with dev (prompts 0-99) and held-out (100-199) totals. Learning is online from prompt 0.

Variants
  prod            production TreePolicy (share ranking)
  bucket          production calibrated ranker (rank_calibration, task 3)
  qd_prod / qd_bucket
                  + one more source: an index of the drafter's own greedy drafts from earlier rounds (all tokens Q
                  produced, also those P rejected), kept across prompts, prior QD_PRIOR. Its hits get their own
                  source-kind bit in the bucket cells.
  qd_bucket_x     as qd_bucket, with the Q-draft source's own longest context as an extra cell level.
"""
import sys, json, time
from collections import Counter, deque
import numpy as np
C = "/root/claude-science-work/claude-042486f3/.cache"
sys.path.insert(0, C); sys.path.insert(0, "/home/claude/speculative-world-model/scripts")
import b1lib as L, rv3lib as R3
from retrieval_tree_policy import TreePolicy, key_hits
import rank_calibration as RC
S32 = R3.S
DEV = range(0, 100)


def bit_of(position, qd_pos):
    if position == 0: return 1
    if position == 1: return 2
    if position == qd_pos: return 8
    return 4


def node_candidates(key, sources, settings, top_k, qd_pos=None):
    """rank_calibration.node_candidates with a separate kind bit (8) for the Q-draft source and its longest context."""
    weights, agree, longest, kinds, qd_n = {}, {}, {}, {}, {}
    base, backoff = settings.context_base, settings.backoff
    for position, (index, prior) in enumerate(sources):
        n, hits = index.hits(key)
        if not n:
            continue
        factor = prior * base**n
        bit = bit_of(position, qd_pos)
        for token, prob in hits:
            weights[token] = weights.get(token, 0.) + factor * prob
            agree[token] = agree.get(token, 0) + 1
            if n > longest.get(token, 0):
                longest[token] = n
            kinds[token] = kinds.get(token, 0) | bit
            if position == qd_pos:
                qd_n[token] = n
        if backoff and n > 1:
            fb = factor * backoff
            for token, prob in key_hits(index, key[-(n - 1):]):
                weights[token] = weights.get(token, 0.) + fb * prob
    if not weights:
        return ()
    total = sum(weights.values())
    top = sorted(weights.items(), key=lambda kv: -kv[1])[:top_k]
    return [(token, w / total, (rank, RC.share_bin(w / total), min(agree.get(token, 0), 3), longest.get(token, 0),
                                kinds.get(token, 0), qd_n.get(token, 0), token))
            for rank, (token, w) in enumerate(top)]


class XCalibrator(RC.BucketCalibrator):
    """Bucket table with one more level: the Q-draft source's longest context (0-4)."""
    def __init__(self, smoothing=RC.SMOOTHING, extra=True, tok=False):
        super().__init__(smoothing); self.extra, self.tok = extra, tok
        self.tables = [{} for _ in range(4 + extra + tok)]
    def _lv(self, f, depth):
        d = min(depth, 3)
        lv = [(f[0], f[1]), (f[0], f[1], d), (f[0], f[1], d, f[2], f[3]), (f[0], f[1], d, f[2], f[3], f[4])]
        if self.extra: lv.append((f[0], f[1], d, f[2], f[3], f[4], f[5]))
        if self.tok: lv.append(lv[-1] + (f[6],))
        return lv
    def score(self, share, f, depth):
        p, m = share, self.smoothing
        for table, key in zip(self.tables, self._lv(f, depth)):
            cell = table.get(key)
            if cell is not None:
                p = (cell[0] + m * p) / (cell[1] + m)
        return p
    def update(self, f, depth, hit):
        self.labels += 1
        for table, key in zip(self.tables, self._lv(f, depth)):
            cell = table.get(key)
            if cell is None: table[key] = [hit, 1]
            else: cell[0] += hit; cell[1] += 1


class QDPolicy(RC.CalibratedPolicy):
    def __init__(self, settings, calibrator, qd_pos):
        super().__init__(settings, calibrator); self.qd_pos = qd_pos
    def _node(self, ctx, path):
        key = (ctx + path)[-4:]
        cached = self.nodes.get((key, bool(path)))
        if cached is None:
            top_k = self.settings.children if path else self.settings.root_children
            cached = self.nodes[key, bool(path)] = node_candidates(key, self.sources, self.settings, top_k, self.qd_pos)
        return cached


def make(kind):
    if kind in ("prod", "qd_prod"): return TreePolicy(S32)
    if kind == "bucket": return RC.CalibratedPolicy(S32, RC.BucketCalibrator())
    if kind == "qd_bucket": return QDPolicy(S32, XCalibrator(extra=False), qd_pos=2)
    if kind == "qd_bucket_x": return QDPolicy(S32, XCalibrator(extra=True), qd_pos=2)
    if kind == "tok_bucket": return QDPolicy(S32, XCalibrator(extra=False, tok=True), qd_pos=None)
    if kind == "qd_tok_bucket": return QDPolicy(S32, XCalibrator(extra=False, tok=True), qd_pos=2)
    if kind.startswith("bucket_m"): return QDPolicy(S32, XCalibrator(smoothing=float(kind[8:]), extra=False), qd_pos=None)
    raise ValueError(kind)


def replay(name, kind, qd_prior=1.0, qd_scope="all"):
    """qd_scope: 'all' = every token of each earlier draft; 'rejected' = only the part P rejected."""
    man, seeds, docs, data = R3.setup(name)
    eos = set(man["eos"]); limit = man["draft_length"]; pol = make(kind)
    qd = kind.startswith("qd_")
    bank = L.Index()
    for d in list(seeds) + list(docs): bank.append((), d)
    qdix = L.Index()
    per, ms, stats = [], 0., Counter()
    for ri, ex in enumerate(data):
        pre, y = ex["pre"], ex["y"]; hist = L.Index(); hist.append((), pre); recent = deque(maxlen=4); n = 0
        for rd in ex["rounds"]:
            t, draft = rd["offset"], tuple(rd["draft"]); horizon = min(limit, man["max_new"] - t); prefix = pre + y[:t]
            src = [(hist, 1.0), (bank, 0.75)]
            if qd: src.append((qdix, qd_prior))
            for age, (ctx, tail) in enumerate(reversed(recent)):
                ix = L.Index(); ix.append(ctx, tail); src.append((ix, 1.5 * 0.75 ** age))
            i = 0
            while i < len(draft):
                depth = horizon - i - 1; c0 = time.perf_counter()
                paths = set(pol.build((prefix + draft[:i])[-8:], src, depth, len(prefix) + i - 1, stats))
                j = i
                while j + 1 < len(draft) and draft[j] not in eos and draft[i:j + 1] in paths: j += 1
                if hasattr(pol, "learn"): pol.learn(draft[i:j + 1], eos)
                ms += (time.perf_counter() - c0) * 1000; n += 1; i = j + 1
            hist.append(prefix[-4:], rd["emitted"]); suf = L.mr.rejected_suffix(pre, y, rd, eos)
            if suf[1]: recent.append(suf)
            if qd:
                cut = [k for k, w in enumerate(draft) if w in eos]
                dd = draft[:cut[0]] if cut else draft
                if qd_scope == "all": qdix.append(prefix[-4:], dd)
                elif suf[1]: qdix.append(suf[0], suf[1])
        bank.append((), y); per.append(n)
    dev = sum(per[i] for i in DEV); held = sum(per) - dev
    out = dict(name=name, kind=kind, qd_prior=qd_prior, qd_scope=qd_scope, total=sum(per), dev=dev, held=held,
               per_prompt=per, ms_per_call=ms / max(sum(per), 1))
    print(f"{name:10s} {kind:14s} prior={qd_prior} scope={qd_scope} dev={dev} {out['ms_per_call']:.3f} ms/call",
          flush=True)
    return out
