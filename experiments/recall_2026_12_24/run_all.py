"""Run every CPU replay of the ReCALL plan and score it.  usage: run_all.py WORK_DIR   (PROTOCOL.vi.md holds the gate)
Writes summary.json and per_prompt_calls.csv.gz next to this file; calls.jsonl stays in WORK_DIR."""
from concurrent.futures import ThreadPoolExecutor
import csv
import gzip
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

HERE, WORK = Path(__file__).resolve().parent, Path(sys.argv[1])
VOCAB = {"math": 151936, "code": 151936, "llama": 128256}
SHARE = {"math": .582, "code": .526, "llama": .462}     # drafter share of wall time, fixed2_stop+mem_all, T4
WIDE = 38.46 / 37.47                                    # ms per drafter call, W64 / W32 (placement, fixed2_stop)
GROUPS = {}


def replay(source, name, **options):
    if source in VOCAB and options.get("policy") == "recall":
        options["vocab"] = VOCAB[source]
    out = WORK/"out"/name
    subprocess.run([WORK/"rr", WORK/f"in/{source}.txt", out, *(f"{k}={v}" for k, v in options.items())], check=True)


def many(jobs):
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(lambda j: replay(j[0], j[1], **j[2]), jobs))


def table(name):
    return np.genfromtxt(WORK/f"out/{name}.csv", delimiter=",", names=True)


def groups(source):
    return np.array([p["group"] for p in json.loads((WORK/f"in/{source}.prompts.json").read_text())])


def draws(strata, n=10_000):
    rng, w = np.random.default_rng(20261224), np.zeros((n, len(strata)))
    for g in dict.fromkeys(strata):
        ids = np.where(strata == g)[0]
        w[:, ids] = rng.multinomial(len(ids), [1/len(ids)] * len(ids), n)
    return w


def saved(new, old, w):
    """percent fewer drafter calls than `old`, paired bootstrap over prompts"""
    b = 100 * (1 - (w @ new) / (w @ old))
    return [round(float(100 * (1 - new.sum() / old.sum())), 2), *np.percentile(b, [2.5, 97.5]).round(2).tolist()]


ARMS = {"fixed32": {}, "fixed64": dict(width=64), "bucket32": dict(policy="bucket"), "recall32": dict(policy="recall"),
        "recall64": dict(policy="recall", width=64), "recall64_nolearn": dict(policy="recall", width=64, lr=0),
        "fixed64_store.25": dict(width=64, prior=.25), "bucket64": dict(policy="bucket", width=64),
        "bucket64_drafts": dict(policy="bucket", width=64, draft_prior=.25), "bucket32_drafts": dict(policy="bucket", draft_prior=.25),
        "fixed64_tuned": dict(width=64), "recall64_nodrafts": dict(policy="recall", width=64, drafts=0)}
PAIRS = [("recall64", "fixed32"), ("recall64", "fixed64"), ("recall64", "fixed64_tuned"), ("recall64", "fixed64_store.25"),
         ("recall64", "bucket64_drafts"), ("recall64", "bucket64"), ("bucket64_drafts", "fixed64"), ("bucket64_drafts", "bucket64"), ("bucket64_drafts", "fixed64_tuned"),
         ("bucket32_drafts", "fixed32"), ("bucket32_drafts", "bucket32"), ("recall64", "recall64_nolearn"),
         ("recall64", "recall64_nodrafts"), ("recall64", "recall64_devweights"), ("recall64_devweights", "fixed64_tuned"),
         ("recall32", "fixed32"), ("recall32", "bucket32"),
         ("fixed64", "fixed32"), ("fixed64_tuned", "fixed64"), ("bucket32", "fixed32")]


def score(prefix, arms, pairs, strata, per_prompt):
    t, w = {a: table(f"{prefix}_{a}") for a in arms}, draws(strata)
    for a in arms:
        per_prompt += [(prefix, a, int(r["prompt"]), int(r["tokens"]), int(r["calls"])) for r in t[a]]
    rows = {a: dict(calls=int(x["calls"].sum()), per_100_tokens=round(100 * x["calls"].sum() / x["tokens"].sum(), 2),
                    nodes_per_call=round(x["nodes"].sum() / x["calls"].sum(), 1)) for a, x in t.items()}
    return dict(arms=rows, saved_pct={f"{a} vs {b}": saved(t[a]["calls"], t[b]["calls"], w) for a, b in pairs if a in t and b in t})


def main():
    (WORK/"out").mkdir(parents=True, exist_ok=True)
    subprocess.run(["g++", "-O3", "-march=native", "-std=c++17", HERE/"recall_replay.cpp", "-o", WORK/"rr"], check=True)
    if not (WORK/"in/spec.txt").exists():
        subprocess.run([sys.executable, HERE/"export_logs.py", WORK/"in"], check=True)
    result, per_prompt = {}, []

    checks = [("math", "v_math", {}), ("math_nostore", "v_math_nostore", dict(store=0)), ("llama", "v_llama", {}), ("spec", "v_spec", dict(outto="none"))]
    many(checks)
    result["check_against_gpu"] = {n: [int(table(n)["calls"].sum()), int(table(n)["logged"].sum()), int((table(n)["calls"] == table(n)["logged"]).sum())] for _, n, _ in checks}
    assert all(a == b for a, b, _ in result["check_against_gpu"].values())

    # test 1. Fixed tree tuned on dev; weights learned on dev (post hoc arm: is learning on the test stream needed?)
    grid = (.02, .05, .1, .25, .5, .75)
    many([("dev", f"dev_{p}", dict(width=64, prior=p)) for p in grid] + [("dev", "dev_recall64", dict(policy="recall", width=64, weights=1))])
    dev = {p: int(table(f"dev_{p}")["calls"].sum()) for p in grid}
    prior = min((.1, .25, .5, .75), key=dev.get)
    result["dev"] = dict(calls_by_store_weight=dev, chosen_from_registered_grid=prior, recall64=int(table("dev_recall64")["calls"].sum()))
    arms = dict(ARMS, fixed64_tuned=dict(width=64, prior=prior), recall64_devweights=dict(policy="recall", width=64, lr=0, init=WORK/"out/dev_recall64.weights.csv"))
    many([(w + s, f"t1_{w}{s}_{a}", dict(o, **({"vocab": VOCAB[w], "calls": int(not s), "weights": 1} if o.get("policy") == "recall" else {})))
          for w in VOCAB for s in ("", "_stop") for a, o in arms.items()])
    result["test1"] = {w + s: score(f"t1_{w}{s}", arms, PAIRS, groups(w + s), per_prompt) for w in VOCAB for s in ("", "_stop")}
    # forecast of the speed ratio on T4 from the conditional counts: time = (1 - s) + s * calls ratio * cost ratio
    forecast = {}
    for w, s in SHARE.items():
        c = {a: v["calls"] for a, v in result["test1"][w + "_stop"]["arms"].items()}
        time = {a: 1 - s + s * c[a] / c["fixed32"] * (WIDE if "64" in a else 1) for a in c}
        forecast[w] = {f"recall64 vs {b}": round(time[b] / time["recall64"], 3) for b in ("fixed32", "fixed64", "fixed64_store.25", "fixed64_tuned", "bucket64_drafts", "recall64_nolearn")}
        forecast[w]["recall32 vs fixed32"] = round(time["fixed32"] / time["recall32"], 3)
    result["speed_forecast_T4_conditional"] = forecast

    # cost per call, one process at a time
    cost = {}
    for a in ("fixed32", "fixed64", "recall32", "recall64"):
        runs = []
        for k in range(3):
            replay("math", f"cost_{a}", **ARMS[a])
            x = table(f"cost_{a}")
            runs.append([x[f].sum() / x["calls"].sum() for f in ("build_ms", "learn_ms")] + [x["update_ms"].sum() / x["tokens"].sum()])
        cost[a] = dict(zip(("build_ms_per_call", "learn_ms_per_call", "memory_update_ms_per_token"), np.median(runs, 0).round(4).tolist()))
    extra = sum(cost["recall64"][k] - cost["fixed64"][k] for k in ("build_ms_per_call", "learn_ms_per_call"))
    result["cost_cpp_ms"] = cost
    q = result["test1"]["math"]["saved_pct"]
    result["gate"] = dict(vs_fixed32=q["recall64 vs fixed32"][0], vs_fixed64=q["recall64 vs fixed64"][0], extra_ms_per_call=round(extra, 3),
                          passed=bool(q["recall64 vs fixed32"][0] >= 8 and q["recall64 vs fixed64"][0] >= 3 and extra <= .3))

    # test 2
    t2 = {}
    for k in (0, 1, 4):
        t2 |= {f"fixed_{k}": dict(noise=k), f"recall_{k}": dict(policy="recall", noise=k), f"bucket_{k}": dict(policy="bucket", noise=k)}
        if k:
            t2[f"split_{k}"] = dict(noise=k, prior=.75/(k+1), noise_prior=.75/(k+1))
    many([("math", f"t2_{a}", o) for a, o in t2.items()])
    w = draws(groups("math"))
    result["test2"] = {}
    for a in t2:
        base = table("t2_" + {"split": "fixed"}.get(a[:-2], a[:-2]) + "_0")["calls"]
        x = table(f"t2_{a}")
        lo_hi = [-v for v in saved(x["calls"], base, w)]
        result["test2"][a] = dict(calls=int(x["calls"].sum()), per_100_tokens=round(100 * x["calls"].sum() / x["tokens"].sum(), 2), increase_pct=[lo_hi[0] + 0., lo_hi[2] + 0., lo_hi[1] + 0.])
        per_prompt += [("t2", a, int(r["prompt"]), int(r["tokens"]), int(r["calls"])) for r in x]

    # test 3
    g, pick = groups("mix"), {0: [], 1: []}
    for name in dict.fromkeys(g):
        ids = np.where(g == name)[0]
        pick[int(ids[0] >= 200)] += ids[:50].tolist()
    t3 = {"fixed": dict(width=64), "frozen": dict(policy="recall", width=64, freeze=50, weights=1), "continual": dict(policy="recall", width=64, weights=1),
          "nolearn": dict(policy="recall", width=64, lr=0)}
    for s in range(1, 11):
        rng = np.random.default_rng(s)
        a = {d: rng.permutation(pick[d]) for d in (0, 1)}
        f = 0 if s % 2 else 1
        np.savetxt(WORK/f"in/order_{s}.txt", np.concatenate([a[f][:50], a[1-f][:50], a[f][50:], a[1-f][50:]]), fmt="%d")
    many([("mix", f"t3_{a}_{s}", dict(o, order=WORK/f"in/order_{s}.txt")) for s in range(1, 11) for a, o in t3.items()])
    use = np.array(sorted(pick[0] + pick[1]))
    late, blocks, after, each = {a: np.zeros((10, 400)) for a in t3}, {a: [] for a in t3}, {a: [] for a in t3}, []
    for s in range(1, 11):
        for a in t3:
            x = table(f"t3_{a}_{s}")
            late[a][s-1, x["prompt"][50:].astype(int)] = x["calls"][50:]
            rate = lambda k: 100 * x["calls"][k].sum() / x["tokens"][k].sum()
            blocks[a].append([rate(slice(i, i + 50)) for i in range(0, 200, 50)])
            after[a].append([rate(slice(i, i + 10)) for i in (50, 100, 150)])
            per_prompt += [(f"t3_{s}", a, int(r["prompt"]), int(r["tokens"]), int(r["calls"])) for r in x]
        each.append(round(float(100 * (1 - late["continual"][s-1].sum() / late["frozen"][s-1].sum())), 2))
    w, mean = draws(g[use]), {a: late[a].mean(0)[use] for a in t3}
    result["test3"] = dict(per_100_tokens_by_block={a: dict(math_first=np.mean(blocks[a][0::2], 0).round(2).tolist(), code_first=np.mean(blocks[a][1::2], 0).round(2).tolist()) for a in t3},
                           first_10_after_switch={a: np.mean(after[a], 0).round(2).tolist() for a in t3},
                           saved_blocks_2_4_pct={f"continual vs {b}": saved(mean["continual"], mean[b], w) for b in ("frozen", "fixed", "nolearn")} |
                                                {f"frozen vs {b}": saved(mean["frozen"], mean[b], w) for b in ("fixed", "nolearn")},
                           continual_vs_frozen_by_order=each, orders_same_sign=int(sum(v > 0 for v in each)))

    # test 5, the two Spec-Bench groups with fixed-draft logs
    t5 = {k: arms[k] for k in ("fixed32", "fixed64", "fixed64_tuned", "recall32", "recall64", "recall64_nolearn")}
    many([("spec", f"t5_{a}", o) for a, o in t5.items()])
    plan, x = json.loads((WORK/"in/spec.prompts.json").read_text()), {a: table(f"t5_{a}") for a in t5}
    question = np.array([p["id"].split(":")[0] for p in plan])
    result["test5"] = {}
    for part in ("mt", "sum"):
        names = [q for q in dict.fromkeys(question) if groups("spec")[question == q][0] == part]
        total = {a: np.array([x[a]["calls"][question == q].sum() for q in names]) for a in t5}
        tokens = sum(x["fixed32"]["tokens"][question == q].sum() for q in names)
        w = draws(np.array(["one"] * len(names)))
        result["test5"][part] = dict(per_100_tokens={a: round(float(100 * total[a].sum() / tokens), 2) for a in t5},
                                     saved_pct={f"{a} vs {b}": saved(total[a], total[b], w) for a, b in PAIRS if a in t5 and b in t5})
    for a in t5:
        per_prompt += [("t5", a, int(r["prompt"]), int(r["tokens"]), int(r["calls"])) for r in x[a]]

    (HERE/"summary.json").write_text(json.dumps(result, indent=1) + "\n")
    with gzip.open(HERE/"per_prompt_calls.csv.gz", "wt", newline="") as f:
        out = csv.writer(f)
        out.writerow(("run", "arm", "prompt", "tokens", "calls"))
        out.writerows(per_prompt)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
