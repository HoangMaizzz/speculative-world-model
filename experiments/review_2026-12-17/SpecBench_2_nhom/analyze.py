"""Paired analysis of the two preregistered Spec-Bench subsets. Requires numpy."""
import argparse
import csv
import itertools
import json
from collections import Counter
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
ARMS = "AR TR PLD SD F11 A11 A01 A10".split()
F = "F00 F01 F10 F11 Fprev".split()
KEY = ["question_id", "turn"]
COLS = KEY + ["draft_tokens", "q_gpu"] + F + [
    a+"_"+c for a in ARMS for c in ("wall_ms", "tokens", "prefill_ms")
]
B = 10000
SEED = 8127


def key(row):
    return int(row["question_id"]), int(row["turn"])


def schedule():
    with (ROOT/"schedule.csv").open(encoding="utf-8-sig", newline="") as fp:
        rows = list(csv.DictReader(fp))
    expected = {(i, t) for i in range(81,161) for t in (1,2)} | {(i,1) for i in range(241,321)}
    assert len(rows) == 240 and {key(r) for r in rows} == expected
    for group,turn in [("mt",1),("mt",2),("sum",1)]:
        orders = [[r["arm"+str(i)] for i in range(1,9)] for r in rows
                  if r["group"] == group and int(r["turn"]) == turn]
        assert len(orders) == 80 and all(sorted(s)==sorted(ARMS) for s in orders)
        assert all(Counter(pos)==Counter({a:10 for a in ARMS}) for pos in zip(*orders))
        assert Counter(p for s in orders for p in zip(s,s[1:])) == Counter(
            {p:10 for p in itertools.permutations(ARMS,2)})
    return rows


def get_data(path):
    with path.open(encoding="utf-8-sig", newline="") as fp:
        rows = list(csv.DictReader(fp))
    assert len(rows)==240 and {key(r) for r in rows} == {key(r) for r in schedule()}, "Check IDs"
    out = {}
    for r in rows:
        k = key(r)
        v = {c:float(r[c]) for c in COLS[2:]}
        if not all(np.isfinite(x) and x>=0 for x in v.values()):
            raise ValueError(k)
        for c in ["draft_tokens","q_gpu"] + F + [a+"_tokens" for a in ARMS]:
            if v[c] < 1 or not v[c].is_integer():
                raise ValueError((k,c))
        if any(v[c]>v["draft_tokens"] for c in F):
            raise ValueError(("too many packets",k))
        if v["F11"] != v["q_gpu"] or (k[1]==1 and v["Fprev"]!=v["F11"]):
            raise ValueError(("failed replay or history check",k))
        for a in ARMS:
            if v[a+"_wall_ms"] <= v[a+"_prefill_ms"] or v[a+"_tokens"]>256:
                raise ValueError((k,a))
        out[k] = v
    return out


def analyze(data):
    rng = np.random.default_rng(SEED)
    results = {}
    def record(name,z):
        results[name] = {"value":float(z[0]),"ci95":np.quantile(z[1:],[.025,.975]).tolist()}
    saved = {}
    for group, ids, turns in [("sum",list(range(241,321)),[1]),
            ("mt",list(range(81,161)),[1,2]),
            ("mt_other", [i for i in range(81,161) if not 111<=i<=130],[1,2])]:
        n=len(ids)
        draw=np.vstack([np.arange(n),rng.integers(n,size=(B,n))])
        def vec(c,ts=turns):
            return np.array([sum(data[i,t][c] for t in ts) for i in ids])
        def total(c,ts=turns):
            return vec(c,ts)[draw].sum(axis=1)
        def change(base,arm,ts=turns):
            return 100*(1-total(arm,ts)/total(base,ts))
        def time(a,decode=False):
            t=total(a+"_wall_ms")
            if decode:
                t-=total(a+"_prefill_ms")
            return t/total(a+"_tokens")
        g=change("F01","F11")
        interaction=change("F00","F01")-change("F10","F11")
        adaptive=100*(1-time("A11")/time("A01"))
        g0=change("F00","F10")
        saved[group]=(g,interaction,adaptive,g0)
        record(group+"_prompt_gain_without_corpus_pp",g0)
        record(group+"_prompt_gain_pp",g)
        record(group+"_corpus_gain_without_prompt_pp",change("F00","F01"))
        record(group+"_corpus_gain_with_prompt_pp",change("F10","F11"))
        record(group+"_interaction_pp",interaction)
        record(group+"_interaction_calls_per_100_draft",
               100*(total("F00")-total("F01")-total("F10")+total("F11"))/total("draft_tokens"))
        record(group+"_adaptive_prompt_latency_reduction_pp",adaptive)
        record(group+"_adaptive_corpus_latency_reduction_pp",100*(1-time("A11")/time("A10")))
        record(group+"_F11_calls_per_100_draft",100*total("F11")/total("draft_tokens"))
        if group!="sum":
            record(group+"_prev_gain_turn2_pp",change("Fprev","F11",[2]))
            for t in turns:
                record(group+"_prompt_gain_turn"+str(t)+"_pp",change("F01","F11",[t]))
        for a in ARMS:
            record(group+"_"+a+"_ms_per_token",time(a))
            record(group+"_A11_vs_"+a+"_speedup",time(a)/time("A11"))
            record(group+"_A11_vs_"+a+"_decode_speedup",time(a,True)/time("A11",True))
        best=np.minimum.reduce([time(a) for a in ("TR","PLD","SD")])
        record(group+"_A11_vs_best_speedup",best/time("A11"))
    for i,name in enumerate(("prompt_delta_pp","interaction_delta_pp","adaptive_delta_pp","prompt_delta_without_corpus_pp")):
        record(name,saved["sum"][i]-saved["mt"][i])
        record(name+"_exclude_math_code",saved["sum"][i]-saved["mt_other"][i])
    return results

def test():
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        path=Path(d)/"synthetic.csv"
        with path.open("w",encoding="utf-8",newline="") as fp:
            writer=csv.writer(fp)
            writer.writerow(COLS)
            for row in schedule():
                i,t=key(row)
                full=80 if i>=241 else 90
                writer.writerow([i,t,220,full,110,100,100,full,full if t==1 else 100]+
                    [x for a in ARMS for x in (1000 if a=="A11" else 1600,100,200)])
        y=analyze(get_data(path))
        for k,v in {"prompt_delta_pp":10,"mt_prev_gain_turn2_pp":10,
                "sum_A11_vs_best_speedup":1.6,"mt_A11_vs_AR_decode_speedup":1.75}.items():
            assert np.isclose(y[k]["value"],v) and np.allclose(y[k]["ci95"],v)
    print("Synthetic checks passed. Schedule: 240 requests, balanced orders and predecessors.")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("input",type=Path,nargs="?")
    p.add_argument("--test",action="store_true")
    p.add_argument("--template",type=Path)
    args=p.parse_args()
    if args.test:
        test()
    if args.template:
        with args.template.open("x",encoding="utf-8",newline="") as fp:
            w=csv.writer(fp)
            w.writerow(COLS)
            for row in schedule():
                w.writerow(list(key(row))+[""]*(len(COLS)-2))
    if args.input:
        print(json.dumps({"seed":SEED,"bootstrap":B,"results":analyze(get_data(args.input))},indent=2))
    if not (args.test or args.template or args.input):
        p.print_help()
