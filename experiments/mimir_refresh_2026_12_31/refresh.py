"""Does it pay to choose again when the sources change?  CPU only, exploratory: written after the data were seen, no registered prediction.

usage (from the repository root):  PYTHONPATH=scripts:src python experiments/mimir_refresh_2026_12_31/refresh.py [replay] [score]
  replay   prices five policies on the drafts of arm N1 of session 17 (reference: tuned policy without a store) -> calls.npz, about 25 minutes
  score    selectors on calls.npz and on the logged calls of sessions 12, 14, 16 and 17                          -> scores.json, about 5 minutes

Drafts do not depend on the policy that is drawn, so one recorded run prices every policy and every selector. A stream is 40 requests in four
blocks; two outside sources hold (store, C1), (C2, C1), (C2, store), (store, C1): the useful source leaves, comes back in the other place, then
returns. `stable` keeps (store, C1). Each stream starts from an empty memory. 28 streams: 7 disjoint sets of 40 prompts in the order of
session 17 and three shuffles of the same 300 prompts, so the 28 are not independent; intervals use the 7 disjoint streams (t, 6 degrees)."""

import csv
import json
from math import log
from pathlib import Path
from random import Random
import subprocess
import sys
import tempfile
from zipfile import ZipFile

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
NAMES = dict(none="tuned:hrd", first="tuned:hrd0", second="tuned:hrd1", merged="tuned:hrd2", learned="mimirx:hrd01")
SMALL, CAPS, SIZE, SETS = 32768, (128, 256), 40, 7
SETTINGS = ("small_text", "small_noise", "small_same", "full_text", "full_noise")
SHARE, RATE = .001, .28             # Fixed Share: the numbers of the draft plan
GRID = [(g, e, a) for g in (.003, .01, .03, .1, .3) for e in (.02, .05, .15) for a in (0., SHARE)]


def streams():
    orders = [list(range(300))] + [Random(f"refresh:{k}").sample(range(300), 300) for k in range(3)]
    return [o[SIZE*k:SIZE*(k + 1)] for o in orders for k in range(SETS)]


def plan(kind, j):
    """block and content of the two places for every request; 0 store, 1 and 2: C1 and C2. Odd streams swap the places."""
    cuts = (12, 22, 30) if j % 2 else (10, 18, 30)
    held = {"refresh": ((0, 1), (2, 1), (2, 0), (0, 1)), "stable": ((0, 1),) * 4}[kind]
    blocks = [sum(t >= c for c in cuts) for t in range(SIZE)]
    return [(b, held[b][::-1] if j % 2 else held[b]) for b in blocks]


# ---- replay
def workload():
    import mimir_scenario9b
    prompts, _, documents, _, eos, _ = mimir_scenario9b.workload()
    with ZipFile(ROOT/"experiments/mimir_session17/mimir_session17.zip") as z:
        runs = {r["id"]: r["runs"]["N1"]["rounds"] for r in (json.loads(z.read(n)) for n in z.namelist() if n.startswith("N/"))}
    return [(pid, prompt, runs[pid]) for pid, _, prompt in prompts], [list(d) for d in documents], eos


def corrupted(documents, k):
    """the same contexts, the next token drawn from the same document: useless source k of the decoder"""
    from mimir_engine import ints, library
    lib = library()
    g, out = lib.rng_new(1, k), []
    for d in documents:
        buffer = ints([0]*len(d))
        lib.rng_next(g, ints(d), len(d), buffer)
        out.append((d, list(buffer)))
    lib.rng_free(g)
    return out


def contents(setting, documents):
    """store, C1 and C2, as lists of (document, next tokens or [])"""
    import gzip
    order = Random("refresh:store").sample(range(len(documents)), len(documents))
    parts, i = [], 0
    for _ in range(3):          # three disjoint parts of about SMALL tokens
        part, n = [], 0
        while n < SMALL:
            part.append(order[i])
            n, i = n + len(documents[order[i]]), i + 1
        parts.append(part)
    size, other = setting.split("_")
    kept = parts[0] if size == "small" else range(len(documents))
    store = [(documents[i], []) for i in kept]
    if other == "noise":
        return [store] + [[x[i] for i in kept] for x in (corrupted(documents, 0), corrupted(documents, 1))]
    if other == "same":
        return [store] + [[(documents[i], []) for i in p] for p in parts[1:]]
    texts = json.loads(gzip.decompress((ROOT/"configs/mimir_unrelated.json.gz").read_bytes()))
    return [store] + [[(d, []) for n in names for d in texts[n]] for names in (("news_articles",), ("dialogue_answers", "dialogue_questions"))]


def price(pool, prompts, eos, names, sources, streams, limit):
    """calls of every policy, one array (request, V_1 ... V_K) per stream; a stream is a list of (prompt index, content of each source)"""
    out, put = [], lambda *lists: out.extend(np.concatenate([[len(x)], x]) for x in lists)
    put(sorted(eos))
    out.append([151936, limit, len(pool)])
    for documents in pool:
        out.append([len(documents)])
        for document in documents:
            put(*document)
    out.append([len(prompts)])
    for _, prompt, rounds in prompts:
        put(prompt)
        rounds = [r for r in rounds if r["offset"] < limit]
        out.append([len(rounds)])
        for r in rounds:
            put(r["draft"], r["emitted"])
            out.append([r["main_accepted"], r["offset"]])
    out.append([len(names)])
    put(*(list(n.encode()) for n in names))
    out.append([sources, len(streams)])
    for s in streams:
        out.append([len(s)] + [x for i, held in s for x in (i, *held)])
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        np.concatenate(out).astype(np.int32).tofile(d/"in")
        subprocess.run(["g++", "-O3", "-std=c++17", f"-I{ROOT/'scripts'}", str(HERE/"refresh.cpp"), "-o", str(d/"refresh")], check=True)
        subprocess.run([str(d/"refresh"), str(d/"in"), str(d/"out")], check=True)
        rows = np.loadtxt(d/"out", dtype=np.int32, ndmin=2)
    return [rows[rows[:, 0] == s, 1:] for s in range(len(streams))]


def replay():
    prompts, documents, eos = workload()
    alone = price([], prompts, eos, [NAMES["none"]], 0, [[(i, ()) for i in range(300)]], 256)[0][:, 1]
    logged = [r["V"][0] for _, _, rounds in prompts for r in rounds]
    assert alone.tolist() == logged, "the reference alone must need the logged calls"
    out, both = dict(check=len(logged)), {(0, 1): 3, (1, 2): 4, (0, 2): 5}
    for setting in SETTINGS:
        store, c1, c2 = contents(setting, documents)
        pool = [store, c1, c2, store + c1, c1 + c2, store + c2]
        jobs = [[(i, (*held, both[tuple(sorted(held))])) for i, (_, held) in zip(s, plan(kind, j), strict=True)] for kind in ("refresh", "stable") for j, s in enumerate(streams())]
        for limit in CAPS:
            for j, x in enumerate(price(pool, prompts, eos, list(NAMES.values()), 3, jobs, limit)):
                out[f"{setting}/{limit}/{('refresh', 'stable')[j // (4*SETS)]}/{j % (4*SETS)}"] = x.astype(np.int16)
            print(setting, limit, flush=True)
    np.savez_compressed(HERE/"calls.npz", **out)


# ---- selectors on a matrix V (rounds x policies); request: the request of each round
def fixed_share(V, rate=RATE, share=SHARE):
    p, total = np.ones(V.shape[1]) / V.shape[1], 0.
    for v in V:
        total += p @ v
        q = p * np.exp(-rate * (v - v.min()))
        q /= q.sum()
        p = (1 - share)*q + share*(1 - q)/(len(q) - 1)
    return total


def algorithm1(V):
    """expected calls of MimirDraft in every round (mimir_selection.probabilities)"""
    before, spread = V.cumsum(0) - V, np.ptp(V, axis=1)**2
    rate = 2*np.sqrt(log(V.shape[1]) / (225 + spread.cumsum() - spread))
    w = np.exp(-rate[:, None]*(before - before.min(1, keepdims=True)))
    return (w*V).sum(1) / w.sum(1)


def leader(V, start=None):
    """in every round the policy with the fewest calls since round start[t]"""
    c, t = np.vstack([np.zeros(V.shape[1]), V.cumsum(0)]), np.arange(len(V))
    return V[t, (c[t] - c[0 if start is None else start]).argmin(1)].sum()


def bandit(V, rate, explore, share, seeds):
    """the draw sees only the calls of the policy it chose (EXP3); mean over seeds"""
    K, rng, row = V.shape[1], np.random.default_rng(3101), np.arange(seeds)
    p, total = np.full((seeds, K), 1/K), 0.
    for v in V:
        q = (1 - explore)*p + explore/K
        k = np.minimum((rng.random(seeds)[:, None] > q.cumsum(1)).sum(1), K - 1)
        total += v[k].mean()
        loss = np.zeros((seeds, K))
        loss[row, k] = (v[k] - 1) / q[row, k]
        w = p * np.exp(-rate*(loss - loss.min(1, keepdims=True)))
        w /= w.sum(1, keepdims=True)
        p = (1 - share)*w + share*(1 - w)/(K - 1)
    return total


def best_bandit(matrices):
    """the setting that is best on these very matrices: this favours the bandit"""
    g = min(GRID, key=lambda x: sum(log(bandit(V, *x, 40)) for V in matrices))
    return g, [bandit(V, *g, 200) for V in matrices]


def oracle(V, request, changes):
    """fewest calls with at most `changes` changes of policy between requests, the future known"""
    best = np.full((changes + 1, V.shape[1]), np.inf)
    best[0] = 0
    for t in np.unique(request):
        old = best.copy()
        best[1:] = np.minimum(old[1:], old[:-1].min(1, keepdims=True))
        best += V[request == t].sum(0)
    return best.min()


def selectors(x, kind, j):
    request, V, rows = x[:, 0], x[:, 1:].astype(float), np.arange(len(x))
    held = plan(kind, j)
    block = np.array([held[t][0] for t in request]) * (kind == "refresh")
    expected, ten = algorithm1(V), np.searchsorted(request, 10)
    known = np.array([1 + held[t][1].index(0) if 0 in held[t][1] else 0 for t in request])      # told where the store is
    return dict(zip(NAMES, V.sum(0))) | dict(
        fixed_share=fixed_share(V), algorithm1=expected.sum(), two=algorithm1(V[:, [0, 4]]).sum(), follow_leader=leader(V),
        follow_leader_3_requests=leader(V, np.searchsorted(request, request - 3)), follow_leader_reset=leader(V, np.searchsorted(block, block)),
        ten_requests=expected[:ten].sum() + V[ten:, V[:ten].sum(0).argmin()].sum(), told_source=V[rows, known].sum(),
        best_fixed=V.sum(0).min(), oracle3=oracle(V, request, 3), oracle_round=V.min(1).sum())


def saving(a, b):
    """percent fewer calls of a than b, stream by stream"""
    x = 100*(1 - np.asarray(a)/np.asarray(b))
    first = x[:SETS]
    half = 2.447*first.std(ddof=1)/SETS**.5
    return dict(mean=round(x.mean(), 2), low=round(x.min(), 2), high=round(x.max(), 2), wins=int((x > 0).sum()), of=len(x), disjoint=[round(first.mean(), 2), round(first.mean() - half, 2), round(first.mean() + half, 2)])


PAIRS = [("fixed_share", "learned"), ("algorithm1", "learned"), ("fixed_share", "algorithm1"), ("algorithm1", "two"), ("algorithm1", "follow_leader"), ("algorithm1", "ten_requests"),
         ("algorithm1", "told_source"), ("algorithm1", "merged"), ("oracle3", "best_fixed"), ("oracle_round", "best_fixed")]


def logged():
    """selectors on the calls that the GPU runs logged; the drafts of these arms do not depend on the draw"""
    from mimir_packs import ARMS
    from mimir_selection import KINDS
    names = {(12, "select64"): KINDS, (12, "select64_noise4"): tuple(k + "+" for k in KINDS) + KINDS, **{(n, a): ARMS[p][a].policies for n, p, a in
             ((14, "A", "A8"), (14, "A", "A10"), (16, "M", "M5"), (16, "M", "M7"), (17, "N", "N3"), (17, "N", "N6"), (17, "N", "N8"))}}
    guide = {(12, "select64"): 2, (12, "select64_noise4"): 7, (17, "N8"): 2}
    out = {}
    for n in (12, 14, 16, 17):
        rows = {a: [] for m, a in names if m == n}
        with ZipFile(ROOT/f"experiments/mimir_session{n}/mimir_session{n}.zip") as z:
            for line in z.open("per_round.jsonl"):
                r = json.loads(line)
                if r["arm"] in rows:
                    rows[r["arm"]].append((r["prompt"], r["V"]))
        for a, x in rows.items():
            V, policies = np.array([v for _, v in x], float), names[n, a]
            request = np.cumsum([0] + [p != q for (p, _), (q, _) in zip(x[1:], x)])
            assert V.shape[1] == len(policies) and request[-1] == 299
            learned, ten, expected = next(k for k, p in enumerate(policies) if p.startswith("mimirx")), np.searchsorted(request, 10), algorithm1(V)
            setting, (chosen,) = best_bandit([V])
            two = algorithm1(V[:, [guide.get((n, a), 0), learned]]).sum()
            calls = dict(best_fixed=V.sum(0).min(), learned=V[:, learned].sum(), algorithm1=expected.sum(), follow_leader=leader(V), two=two,
                         ten_requests=expected[:ten].sum() + V[ten:, V[:ten].sum(0).argmin()].sum(), bandit=chosen, oracle3=oracle(V, request, 3))
            out[f"{n}/{a}"] = dict(policies=len(policies), best=policies[int(V.sum(0).argmin())], bandit_setting=setting, calls={k: round(float(v), 1) for k, v in calls.items()},
                                   algorithm1_saves_pct={k: round(100*(1 - calls["algorithm1"]/calls[k]), 2) for k in ("bandit", "follow_leader", "two", "ten_requests", "learned")})
    return out


def score():
    data, out = np.load(HERE/"calls.npz"), dict(rounds_checked=0, streams={}, logged={})
    out["rounds_checked"] = int(data["check"])
    for setting in SETTINGS:
        for limit in CAPS:
            for kind in ("refresh", "stable"):
                x = [data[f"{setting}/{limit}/{kind}/{j}"] for j in range(4*SETS)]
                rows = [selectors(m, kind, j) for j, m in enumerate(x)]
                calls = {k: [r[k] for r in rows] for k in rows[0]}
                chosen, calls["bandit"] = best_bandit([m[:, 1:].astype(float) for m in x])
                out["streams"][f"{setting}/{limit}/{kind}"] = dict(
                    rounds=round(float(np.mean([len(m) for m in x]))), calls=round(float(np.mean(calls["algorithm1"]))), bandit_setting=chosen,
                    saves_over_none_pct={k: round(100*(1 - np.exp(np.mean(np.log(np.array(v)/calls["none"])))), 2) for k, v in calls.items()},
                    pairs={f"{a} over {b}": saving(calls[a], calls[b]) for a, b in [*PAIRS, ("fixed_share", "bandit"), ("algorithm1", "bandit")]})
    out["logged"] = logged()
    (HERE/"scores.json").write_text(json.dumps(out, indent=1) + "\n")
    with (HERE/"scores.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["setting", "limit", "schedule", "comparison", "mean_pct", "low", "high", "wins", "of", "disjoint_mean", "disjoint_low", "disjoint_high"])
        for name, x in out["streams"].items():
            for pair, s in x["pairs"].items():
                w.writerow([*name.split("/"), pair, s["mean"], s["low"], s["high"], s["wins"], s["of"], *s["disjoint"]])


if __name__ == "__main__":
    for step in sys.argv[1:] or ("replay", "score"):
        dict(replay=replay, score=score)[step]()
