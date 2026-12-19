"""CPU-only replay plus correctness, latency and preregistered statistics."""
import argparse
from collections import Counter, defaultdict, deque
import csv
import json
from pathlib import Path
import sys

import numpy as np

from analyze import COLS, analyze, get_data, key as tuple_key, schedule
from cpu_index import Index
from specbench_common import HERE, LIMIT, ARMS, atomic_json, build_history, digest, key, restore
sys.path.insert(0,str(HERE/"repo"/"scripts"))
from retrieval_tree_policy import ARMS as TREE_ARMS, TreePolicy, edge_weights

TREE = TreePolicy(TREE_ARMS["w32_backoff"])
LEVELS = {"F00":(False,0),"F01":(False,1),"F10":(True,0),"F11":(True,1),"Fprev":(True,1)}


def count_packets(prefix, draft, horizon, sources, eos):
    i = calls = 0
    while i<len(draft):
        paths = TREE.build((prefix+draft[:i])[-8:],sources,horizon-i-1,len(prefix)+i-1,Counter())
        j = i
        while j+1<len(draft) and draft[j] not in eos and draft[i:j+1] in paths:
            j += 1
        i = j+1
        calls += 1
    return calls


def replay(row, banks, limit, eos, special_ids=()):
    prompt = tuple(row["prompt_tokens"])
    truth = row["runs"]["F11"]
    prev_omit = row["prev_omit"]
    if (row["turn"]==1) != (not prev_omit):
        raise ValueError("Invalid previous-turn mask")
    all_states = {name:build_history(Index,prompt,omit=prev_omit if name=="Fprev"
                                else (() if enabled else range(len(prompt))))
                  for name,(enabled,_) in LEVELS.items()}
    totals = Counter()
    parts = {name:Counter() for name in LEVELS}
    recent = deque(maxlen=4)
    for rd in truth["rounds"]:
        offset = len(prompt)-len(row["prompt_tokens"])
        if rd["offset"] != offset:
            raise ValueError("Trace offset mismatch")
        draft, emitted = tuple(rd["draft"]),tuple(rd["emitted"])
        horizon = min(16,limit-offset)
        if not (draft and (len(draft)==horizon or draft[-1] in eos) and len(draft)<=horizon
                and not eos.intersection(draft[:-1])):
            raise ValueError(f"F11 not a fixed-horizon trace: {key(row)}, {offset}")
        src = [(idx,1.5*.75**age) for age,idx in enumerate(reversed(recent))]
        weights = {}
        totals["draft_tokens"] += len(draft)
        totals["interior"] += len(draft)-1
        for name,ix in all_states.items():
            sources = [(ix,1.),(banks[LEVELS[name][1]],.75)]+src
            calls = count_packets(prompt,draft,horizon,sources,eos)
            if name=="F11" and calls!=rd["q_packets"]:
                raise ValueError(f"Factual replay mismatch on {key(row)}, offset {offset}")
            totals[name] += calls
            per_pos = [edge_weights((prompt+draft[:i])[-8:],sources,TREE.settings)
                       for i in range(len(draft)-1)]
            miss = sum(t not in w for t,w in zip(draft,per_pos))
            filtered = sum(t in w and t not in dict(w.most_common(6)) for t,w in zip(draft,per_pos))
            extra = calls-(1+miss+filtered)
            if extra<0:
                raise ValueError("Packet count below the fixed-top-6 floor")
            parts[name].update(R=1,U=miss,K=filtered,E=extra)
            if name in ("F11","F01"):
                weights[name] = per_pos
        for t,a,b in zip(draft,weights["F11"],weights["F01"]):
            totals["added"] += t in a and t not in b
            totals["lost"] += t not in a and t in b
        accepted = rd["main_accepted"]
        if accepted < min(len(draft),len(emitted)):
            tail = draft[accepted+1:]
            tail = tail[:next((i for i,t in enumerate(tail) if t in eos),len(tail))]
            if tail:
                ix = Index()
                ix.append((prompt+draft[:accepted+1])[-4:],tail)
                recent.append(ix)
        for ix in all_states.values():
            ix.append(prompt[-4:],emitted)
        prompt += emitted
    if list(prompt[len(row["prompt_tokens"]):])!=truth["tokens"]:
        raise ValueError(f"Trace output mismatch on {key(row)}")
    n = totals["draft_tokens"]
    clean_prompt = set(row["content_tokens"])
    clean_draft = {t for rd in truth["rounds"] for t in rd["draft"]}
    clean_draft.difference_update(set(special_ids)|eos)
    jaccard = len(clean_prompt & clean_draft)/max(1,len(clean_prompt | clean_draft))
    return dict(question_id=row["question_id"],turn=row["turn"],q_gpu=sum(rd["q_packets"] for rd in truth["rounds"]),
                F00=totals["F00"],F01=totals["F01"],F10=totals["F10"],F11=totals["F11"],Fprev=totals["Fprev"],
                draft_tokens=n, interior=totals["interior"], marginal_added=totals["added"],
                marginal_lost=totals["lost"], prompt_length=len(row["prompt_tokens"]),
                jaccard_weighted=jaccard*n, parts=parts)


def coverage(rows):
    result = {}
    for g,a,b in (("mt",81,160),("sum",241,320)):
        items = defaultdict(Counter)
        for row in rows:
            q = row["question_id"]
            if a<=q<=b:
                items[q].update({k:v for k,v in row.items() if k not in ("parts","question_id","turn")})
        x,y = [],[]
        ids = np.array(sorted(items))
        for q in ids:
            r = items[q]
            x.append([1.,np.log1p(r["prompt_length"]),np.log1p(r["draft_tokens"]),
                      r["jaccard_weighted"]/r["draft_tokens"],r["marginal_added"]/max(1,r["interior"])])
            y.append(100*(1-r["F11"]/r["F01"]))
        x,y = np.array(x),np.array(y)
        sst = np.square(y-y.mean()).sum()
        out = {}
        for n,name in ((4,"baseline"),(5,"with_coverage")):
            pred = np.zeros(len(ids))
            for fold in range(5):
                test = ids%5==fold
                fit = np.linalg.lstsq(x[~test,:n], y[~test], rcond=None)[0]
                pred[test] = x[test,:n]@fit
            out[name+"_r2"] = float(1-np.square(y-pred).sum()/sst) if sst else None
        result[g] = out
    return result


def timing_report(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["group"]].append(row)
    report = {}
    for g,items in groups.items():
        table = {}
        for arm in ARMS:
            runs = [r["runs"][arm] for r in items]
            times = np.asarray([r["counts"]["wall_ms"] for r in runs])
            tokens = sum(len(r["tokens"]) for r in runs)
            counts = Counter()
            for run in runs:
                counts.update(run["counts"])
            table[arm] = dict(n=len(runs),ms_per_token=float(times.sum()/tokens), output_tokens=tokens,
                p50_p95_ms=np.quantile(times,[.5,.95]).tolist(), prefill_ms_per_request=counts["prefill_ms"]/len(runs),
                prompt_index_ms_per_request=counts["prompt_index_ms"]/len(runs),
                q_forwards_per_output=counts["draft_forwards"]/tokens if arm in ("F11","A11","A01","A10") else None,
                over_cap_or_eos_tokens=counts["computed_token_overshoot"] if arm=="PLD" else None,
                p_rounds_per_output=counts["rounds"]/tokens if arm!="PLD" else None,
                peak_extra_gpu_bytes=[max(r["counts"][f"peak_extra_gpu{i}_bytes"] for r in runs) for i in range(2)],
                exact_match=sum(r["match"][arm]["exact"] for r in items), hits_cap=sum(len(r["tokens"])==LIMIT for r in runs))
        report[g] = table
    return report


def evaluate_thresholds(r, sb6, cross):
    def val(k):
        return r[k]["value"]
    def lo(k):
        return r[k]["ci95"][0]
    score = {
        "SB1": val("prompt_delta_pp")>=5 and lo("prompt_delta_pp")>0 and val("sum_prompt_gain_pp")>0,
        "SB2": val("mt_prev_gain_turn2_pp")>=3 and lo("mt_prev_gain_turn2_pp")>0,
        "SB3": val("sum_interaction_pp")>=2 and lo("sum_interaction_pp")>0
               and val("sum_interaction_calls_per_100_draft")>0,
        "SB4": val("sum_adaptive_prompt_latency_reduction_pp")>=3
               and lo("sum_adaptive_prompt_latency_reduction_pp")>0 and val("adaptive_delta_pp")>0,
        "SB5": all(val(f"{g}_A11_vs_{a}_speedup")>=target and lo(f"{g}_A11_vs_{a}_speedup")>1
                   for g in ("mt","sum") for a,target in (("AR",1.5),("TR",1.05),("PLD",1.05),("SD",1.05))),
        "SB6": all(v["with_coverage_r2"] is not None and v["with_coverage_r2"]>=.30
                   and v["with_coverage_r2"]-v["baseline_r2"]>=.15 for v in sb6.values()),
    }
    return dict(thresholds_met=score, primary_crosscheck_complete=len(cross)==2 and
        sum(v["n"] for v in cross.values())==60, primary_crosscheck_flag=any(
        v["flag"] for v in cross.values()))


def main(args):
    root = args.input
    out = args.output
    out.mkdir(parents=True,exist_ok=True)
    if root.is_file():
        restore(root,out/"restored")
        root = out/"restored"
    manifest = json.loads((root/"manifest.json").read_bytes())
    corpus_raw = (root/"corpus_tokens.json").read_bytes()
    if digest(corpus_raw)!=manifest["corpus_sha256"]:
        raise ValueError("Corpus does not match the GPU manifest")
    corpus = json.loads(corpus_raw)
    banks = {0:Index(),1:Index()}
    for level,bank in banks.items():
        for d in corpus["seeds"]+(corpus["corpus"] if level else []):
            bank.append((),d)
    data,measured,output,checks = [],[],[],defaultdict(list)
    for plan in schedule():
        path = root/"rows"/(key(plan)+".json")
        if not path.exists():
            continue
        row = json.loads(path.read_bytes())
        if tuple_key(row)!=tuple_key(plan) or row["group"]!=plan["group"] or row["order"]!=[
                plan[f"arm{i}"] for i in range(1,9)]:
            raise ValueError(f"Schedule mismatch {path}")
        f = replay(row,banks,manifest["limit"],set(manifest["eos"]),manifest["special_ids"])
        output.append(f)
        measured.append(row)
        flat = {k:f[k] for k in COLS if k in f}
        for a in ARMS:
            run = row["runs"][a]
            flat.update({a+"_tokens":len(run["tokens"]), a+"_wall_ms":run["counts"]["wall_ms"],
                         a+"_prefill_ms":run["counts"]["prefill_ms"]})
        data.append(flat)
        path = root/"checks"/(key(plan)+".json")
        if path.exists():
            c = json.loads(path.read_bytes())
            if c["input_sha256"]!=row["input_sha256"]:
                raise ValueError(f"Cross-check input mismatch {path}")
            r = c["result"]
            calls = sum(rd["q_packets"] for rd in r["rounds"])
            checks[row["group"]].append((f["F11"],f["F01"],calls,r["rounds"]==row["runs"]["F11"]["rounds"],
                [(x["offset"],x["draft"]) for x in r["rounds"]]==
                [(x["offset"],x["draft"]) for x in row["runs"]["F11"]["rounds"]]))
        if len(data)%20==0:
            print(f"CPU replay verified {len(data)}/240",flush=True)
    csv_path = out/"measurements_filled.csv"
    with csv_path.open("w",newline="",encoding="utf-8") as fp:
        writer = csv.DictWriter(fp,fieldnames=COLS)
        writer.writeheader()
        writer.writerows(data)
    atomic_json(out/"replay_detail.json",output)
    if len(data)!=240:
        print(f"Partial result {len(data)}/240. Full paired analysis will run on a complete checkpoint.")
        return
    cross = {}
    for group,cs in checks.items():
        f11,f01,gpu,_,draft = zip(*cs)
        relative = sum(f01)/sum(gpu)-1
        cross[group] = dict(n=len(cs), total_relative_error=relative, match=sum(a==b for a,b in zip(f01,gpu)),
            exact_draft=sum(draft),gain_replay=1-sum(f11)/sum(f01),gain_gpu=1-sum(f11)/sum(gpu),
            flag=bool(abs(relative)>.01 or (sum(f01)>sum(f11))!=(sum(gpu)>sum(f11))))
    r = analyze(get_data(csv_path))
    sb6 = coverage(output)
    report = dict(statistics=r,coverage=sb6,crosscheck=cross,performance=timing_report(measured),
                  decisions=evaluate_thresholds(r,sb6,cross))
    atomic_json(out/"summary.json",report)
    for name in ("prompt_delta_pp","mt_prev_gain_turn2_pp","sum_interaction_pp",
                 "sum_adaptive_prompt_latency_reduction_pp","mt_A11_vs_best_speedup","sum_A11_vs_best_speedup"):
        print(name, r[name])
    print(json.dumps(report["decisions"],indent=2),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    main(p.parse_args())
