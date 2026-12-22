"""Exploratory diagnostic on placement, no fitting on other archives.
Only corpus train outputs count as coverage. Fits use unweighted prompts.
"""
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile
import json, csv
import numpy as np

out = Path(__file__).resolve().parent
root = out.parent
with ZipFile(root/'memory_corpus.zip') as z:
    docs = [d for d in map(json.loads,z.open('outputs.jsonl')) if d['dataset'] in ('math_train','gsm8k_train')]
assert len(docs)==3000
freq = Counter(t for d in docs for t in set(d['prompt_tokens']))
common = {t for t,n in freq.items() if n>0.3*len(docs)}
prompts = [set(d['prompt_tokens'])-common for d in docs]
bank = defaultdict(Counter)
for d in docs:
    tokens = d['output_tokens']
    for i in range(4,len(tokens)):
        bank[tuple(tokens[i-4:i])][tokens[i]]+=1

def hit(prefix, tokens):
    seq = prefix[-4:]+tokens
    for i in range(4,len(seq)):
        h=bank.get(tuple(seq[i-4:i]))
        yield (int(bool(h and seq[i] in h)),int(bool(h and h.most_common(1)[0][0]==seq[i])))

ex=[]
with ZipFile(root/'full_eval_results_placement.zip') as z:
    for i,plan in enumerate(json.loads(z.read('manifest.json'))['prompts']):
        row=json.loads(z.read(f'rows/{i:03}.json'))
        assert row['prompt']==plan['id']
        x=row['runs']['fuse_only']
        y=row['runs']['fuse_only+mem_all']
        assert x['tokens']==y['tokens']
        saved=1-y['counts']['draft_forwards']/x['counts']['draft_forwards']
        pre=plan['prompt_tokens']
        query=set(pre)-common
        sim=max(len(query & u)/max(1,len(query | u)) for u in prompts)
        q=[v for rd in x['rounds'] for v in hit(pre+x['tokens'][:rd['offset']],rd['draft'])]
        ex.append([plan['id'],saved,int(plan['dataset']=='gsm8k'),sim,*np.mean(q,0),
                   *np.mean(list(hit(pre,x['tokens'])),0), *np.mean(q[:32],0)])
with open(out/'coverage.csv','w',newline='') as fp:
    w=csv.writer(fp)
    w.writerow(['prompt','Q_saved_fraction','gsm8k','max_jaccard','Q_hit','Q_top1','output_hit','output_top1','first32_hit','first32_top1'])
    w.writerows(ex)
X=np.array([r[1:] for r in ex])
def cv(cols,seed):
    rng=np.random.default_rng(seed)
    fold=np.zeros(len(X),dtype=int)
    for g in (0,1):
        ix=rng.permutation(np.flatnonzero(X[:,1]==g))
        fold[ix]=np.arange(len(ix))%5
    A=np.column_stack([np.ones(len(X)), X[:,cols]])
    y=X[:,0]
    pred=np.empty_like(y)
    for f in range(5):
        train=fold!=f
        pred[~train]=A[~train]@np.linalg.lstsq(A[train],y[train],rcond=None)[0]
    return 1-((pred-y)**2).sum()/((y-y.mean())**2).sum()
for cols in [[1],[2],[1,2],[3],[3,4],[1,2,3,4],[5,6],[7,8],[1,2,7,8]]:
    r=[cv(cols,s) for s in range(20)]
    print(cols,np.round([min(r),np.mean(r),max(r)],4))
