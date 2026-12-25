"""Frozen weights learned on math and code against online learning (CPU replay).  usage: run.py WORK_DIR   (PROTOCOL.vi.md)
WORK_DIR is that of ../recall_2026_12_24/run_all.py: it holds in/order_*.txt and the compiled replay `rr`.
Writes summary.json, per_prompt_calls.csv.gz and the frozen weights (../../configs/mimir_mix_weights.json)."""
from concurrent.futures import ThreadPoolExecutor
import csv
import gzip
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

HERE, WORK = Path(__file__).resolve().parent, Path(sys.argv[1]).resolve()
RECALL = HERE.parent/"recall_2026_12_24"
sys.argv[1] = str(WORK/"in")            # export_logs writes there
sys.path[:0] = [str(RECALL), str(HERE.parents[1]/"scripts")]
import export_logs as E  # noqa: E402

LAYOUTS = {"two": 5, "one": 4}          # memory sources of MimirDraft: request, store(s), rejected drafts, old drafts
SEEDS = range(1, 11)


def inputs():
    math, code = E.corpora("qwen_math"), E.corpora("qwen_code")
    stores = {"two": [math, code], "one": [(math[0] + code[0], math[1] + code[1])]}
    eos, stream_math = E.load("full_eval_results_placement", "fuse_only+mem_all")
    _, all_code = E.load("full_eval_results_tablecode", "chain_store+mem_frozen")
    _, dev = E.load("drafter_swap_100_new_results", "q15:fuse_only")
    mixed = stream_math + all_code      # the order files index this list
    used = set(np.loadtxt(WORK/"in/order_1.txt", dtype=int).tolist())
    assert all(set(np.loadtxt(WORK/f"in/order_{s}.txt", dtype=int).tolist()) == used for s in SEEDS) and len(used) == 200
    rest = [p for i, p in enumerate(mixed) if i >= 200 and i not in used]
    assert len(dev) == len(rest) == 100 and not {p["id"] for p in dev + rest} & {mixed[i]["id"] for i in used}
    learn = [(dev + rest)[i] for i in np.random.default_rng(0).permutation(200)]
    for name in LAYOUTS:
        E.write(f"mf_stream_{name}", eos, stores[name], mixed)
        E.write(f"mf_learn_{name}", eos, stores[name], learn)
        E.write(f"mf_math_{name}", eos, stores[name], dev)
    return np.array([p["group"] for p in mixed]), np.array(sorted(used)), [p["id"] for p in learn]


def replay(source, name, **options):
    options = {"policy": "recall", "width": 64, "vocab": 151936, **options}
    subprocess.run([WORK/"rr", WORK/f"in/{source}.txt", WORK/"out"/name, *(f"{k}={v}" for k, v in options.items())], check=True)


def many(jobs):
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(lambda j: replay(j[0], j[1], **j[2]), jobs))


def table(name):
    return np.genfromtxt(WORK/f"out/{name}.csv", delimiter=",", names=True)


def last_weights(name):
    return [float(x) for x in (WORK/f"out/{name}.weights.csv").read_text().splitlines()[-1].split(",")[1:]]


def main():
    (WORK/"out").mkdir(exist_ok=True)
    subprocess.run(["g++", "-O3", "-march=native", "-std=c++17", RECALL/"recall_replay.cpp", "-o", WORK/"rr"], check=True)
    groups, use, learned_on = inputs()
    many([(f"mf_{s}_{n}", f"mf_{s}_{n}", dict(weights=1)) for n in LAYOUTS for s in ("learn", "math")])
    result, rows = {}, []
    rng, strata, w = np.random.default_rng(20261224), groups[use], np.zeros((10_000, len(use)))
    for g in dict.fromkeys(strata):
        ids = np.where(strata == g)[0]
        w[:, ids] = rng.multinomial(len(ids), [1/len(ids)] * len(ids), 10_000)
    for n in LAYOUTS:
        mix, math = WORK/f"out/mf_learn_{n}.weights.csv", WORK/f"out/mf_math_{n}.weights.csv"
        arms = {"fixed64": dict(policy="fixed"), "online": {}, "frozen50": dict(freeze=50), "math_frozen": dict(lr=0, init=math),
                "mix_frozen": dict(lr=0, init=mix), "mix_then_online": dict(init=mix)}
        many([(f"mf_stream_{n}", f"mf_{n}_{a}_{s}", dict(o, order=WORK/f"in/order_{s}.txt")) for s in SEEDS for a, o in arms.items()])
        calls, tokens, blocks = {a: np.zeros((10, 400)) for a in arms}, np.zeros(400), {}
        for a in arms:
            per = []
            for s in SEEDS:
                x = table(f"mf_{n}_{a}_{s}")
                calls[a][s-1, x["prompt"].astype(int)] = x["calls"]
                tokens[x["prompt"].astype(int)] = x["tokens"]
                per.append([100 * x["calls"][i:i+50].sum() / x["tokens"][i:i+50].sum() for i in range(0, 200, 50)])
                rows += [(n, a, s, int(r["position"]), int(r["prompt"]), int(r["tokens"]), int(r["calls"])) for r in x]
            blocks[a] = dict(math_first=np.mean(per[0::2], 0).round(2).tolist(), code_first=np.mean(per[1::2], 0).round(2).tolist())
        code = np.isin(strata, ("humaneval", "mbpp"))

        def saved(a, b, keep):
            x, y = (calls[k].mean(0)[use] * keep for k in (a, b))
            boot = 100 * (1 - (w @ x) / (w @ y))
            signs = [round(float(100 * (1 - (calls[a][i][use] * keep).sum() / (calls[b][i][use] * keep).sum())), 2) for i in range(10)]
            return dict(pct=[round(float(100 * (1 - x.sum() / y.sum())), 2), *np.percentile(boot, [2.5, 97.5]).round(2).tolist()],
                        orders_positive=sum(v > 0 for v in signs), by_order=signs)
        pairs = [("online", b) for b in arms if b != "online"] + [("mix_frozen", "fixed64"), ("mix_frozen", "math_frozen"), ("mix_then_online", "mix_frozen")]
        result[n] = dict(per_100_tokens={a: round(float(100 * calls[a].mean(0).sum() / tokens.sum()), 2) for a in arms}, by_block=blocks,
                         fewer_calls={part: {f"{a} vs {b}": saved(a, b, keep) for a, b in pairs}
                                      for part, keep in (("all", np.ones(len(use))), ("math", ~code), ("code", code))})
    lo, hi = result["one"]["fewer_calls"]["all"]["online vs mix_frozen"]["pct"][1:]
    result["P126"] = bool(-3 <= lo and hi <= 3)
    weights = last_weights("mf_learn_one")
    assert len(weights) == 168
    (HERE.parents[1]/"configs/mimir_mix_weights.json").write_text(json.dumps(dict(
        note="MimirDraft, W = 64, one store holding the math and code texts, learned online over 100 math dev prompts and 100 code prompts "
             "by experiments/mimir_mixfrozen_2026_12_25/run.py; disjoint from the holdout and from the switch stream",
        sources=["request", "store", "rejected drafts", "old drafts"], prompts=learned_on, weights=weights), indent=1) + "\n")
    (HERE/"summary.json").write_text(json.dumps(result, indent=1) + "\n")
    with gzip.open(HERE/"per_prompt_calls.csv.gz", "wt", newline="") as f:
        out = csv.writer(f)
        out.writerow(("stores", "arm", "order", "position", "prompt", "tokens", "calls"))
        out.writerows(rows)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
