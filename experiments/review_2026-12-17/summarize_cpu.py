"""Summaries with ratios of totals and paired, dataset-stratified bootstrap."""
import csv
from itertools import combinations
from math import factorial
import numpy as np

from experiments_common import OUT, SETTINGS, output_csv

def read(name):
    path = OUT / f"{name}.csv"
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))

def col(rows, key):
    return np.asarray([float(r[key]) for r in rows])

def bootstrap(rows, a, b):
    groups = np.asarray([r["dataset"] for r in rows])
    rng = np.random.default_rng(20261217)
    idx = [
        rng.choice(ids, (5000,len(ids))) for group in sorted(set(groups))
        if len(ids := np.flatnonzero(groups==group))
    ]
    idx = np.concatenate(idx,axis=1)
    savings = 100*(1-b[idx].sum(axis=1)/a[idx].sum(axis=1))
    return dict(saved_pct=100*(1-b.sum()/a.sum()),
                ci_low=float(np.quantile(savings,.025)), ci_high=float(np.quantile(savings,.975)))

def selection_table():
    result = []
    pairs = [
        ("random_mean","jaccard"),("random_mean","p_overlap"),("random_mean","q_overlap"),
        ("p_overlap","best_documents"),("q_overlap","best_documents"),("jaccard","best_documents"),
        ("p_overlap","p_oracle"),("q_overlap","q_oracle"),("jaccard","jaccard_oracle"),
        ("best_documents","oracle_on_best_documents"),("best_documents","joint_oracle"),
        ("full","full_oracle"),("full","best_documents"),("no_corpus","full"),
    ]
    for k in SETTINGS:
        if not (OUT/f"c2_selection_{k}.csv").exists():
            continue
        rows = read(f"c2_selection_{k}")
        for a,b in pairs:
            u,v = col(rows,a),col(rows,b)
            result.append(dict(setting=k,n=len(rows),baseline=a,intervention=b,
                               baseline_calls=u.sum(),intervention_calls=v.sum(),
                               better=int((v < u).sum()), worse=int((v > u).sum()),**bootstrap(rows,u,v)))
    if result:
        output_csv("c2_selection_summary.csv",result)
    return result

def r2(rows, feature_names, response, scheme, condition):
    valid = condition & np.isfinite(response)
    rows = [r for keep,r in zip(valid,rows) if keep]
    y = response[valid]
    if not rows:
        return np.nan
    domains = sorted({r["dataset"] for r in rows})
    columns = []
    for key in feature_names:
        if key=="domain":
            columns.extend(np.asarray([r["dataset"]==d for r in rows],float) for d in domains[1:])
        else:
            columns.append(col(rows,key))
    x = np.column_stack([np.ones(len(y)),*columns])
    pred = np.full(len(y),np.nan)
    if scheme=="blocked":
        folds = np.array_split(np.arange(len(y)),5)
        splits = [(np.concatenate(folds[:j]),folds[j]) for j in range(2,5)]
    else:
        rng = np.random.default_rng(317)
        membership = np.zeros(len(y),int)
        for domain in domains:
            indices = rng.permutation([i for i,r in enumerate(rows) if r["dataset"]==domain])
            membership[indices] = np.arange(len(indices))%5
        splits = [(np.flatnonzero(membership!=j),np.flatnonzero(membership==j)) for j in range(5)]
    for tr,te in splits:
        coef = np.linalg.lstsq(x[tr],y[tr],rcond=None)[0]
        pred[te] = x[te] @ coef
    filled = np.isfinite(pred)
    target = y[filled]
    return 1-((pred[filled]-target)**2).sum()/((target-target.mean())**2).sum()

def source_tables():
    summaries, predictive = [], []
    for name in SETTINGS:
        if not (OUT/f"c2_sources_{name}.csv").exists():
            continue
        rows = read(f"c2_sources_{name}")
        q = np.column_stack([col(rows, f"q{i:02}") for i in range(16)])
        for label, bit in (("history",1),("corpus",2),("rejected",4),("cross_request",8)):
            other = [x for x in (1,2,4,8) if x!=bit]
            shapley = np.zeros(len(rows))
            for size in range(4):
                for included in combinations(other,size):
                    k = sum(included)
                    shapley += factorial(size)*factorial(3-size)/factorial(4)*(q[:,k]-q[:,k+bit])
            total = (q[:,0]-q[:,15]).sum()
            # The reported percentage is the extra calls after removal, above the full arm.
            removed = q[:,15-bit]
            b = bootstrap(rows,q[:,15],removed)
            summaries.append(dict(setting=name,n=len(rows),source=label,full_calls=q[:,15].sum(),
                                  removed_calls=removed.sum(),removal_pct=-b["saved_pct"],
                                  ci_low=-b["ci_high"],ci_high=-b["ci_low"],
                                  shapley_pct=100*shapley.sum()/total))
        options = {
            "dataset": ["domain"], "jaccard":["jaccard"], "dataset_jaccard":["domain","jaccard"],
            "P_full":["p_hit","p_top"], "Q_full":["q_hit","q_top"],
            "Q_full_and_controls":["q_hit","q_top","domain","jaccard"],
            "Q_prefix":["prefix_hit","prefix_top"],
            "Q_prefix_and_controls":["prefix_hit","prefix_top","domain","jaccard"],
        }
        extra = col(rows,"suffix_no_corpus")
        q1 = col(rows,"suffix_with_corpus")
        with np.errstate(invalid="ignore",divide="ignore"):
            response = {"full_gain":1-q[:,15]/q[:,13],"remaining_gain":1-q1/extra}
        for target,y in response.items():
            for key,feats in options.items():
                if target=="remaining_gain" and key in ("P_full","Q_full","Q_full_and_controls"):
                    continue
                for method in ("blocked","random"):
                    predictive.append(dict(setting=name,target=target,features=key,split=method,
                                           n=int(np.isfinite(y).sum()),r2=r2(rows,feats,y,method,np.ones(len(rows),bool))))
    if summaries:
        output_csv("c2_source_summary.csv",summaries)
        output_csv("c2_coverage_summary.csv",predictive)
    return summaries,predictive

if __name__ == "__main__":
    selection_table()
    source_tables()
