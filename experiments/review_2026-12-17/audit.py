"""Compute paired comparisons from the supplied logs. Requires numpy.
Speedups are ratios of aggregate wall ms per generated token. The 95%
percentile bootstrap resamples prompts within dataset, holding traces fixed.
"""
import csv, json, io
from zipfile import ZipFile
from pathlib import Path
from collections import Counter
import numpy as np

out = Path(__file__).resolve().parent
root = out.parent
B = 10000
main, related = 'main_200_run_a_results.zip', 'related_200_results.zip'
p,base,full = 'target_ar','fixed2_stop','fixed2_stop+mem_all'
chain,ca,tree,ta,fake = 'chain_store+mem_frozen','chain+mem_all','fuse_store+mem_frozen','fuse_only+mem_all','fuse_fake+mem_all'
cl,ra = 'fixed2_stop+mem_cluster2','fixed2_stop+mem_rand2'
ar = []
pairs = []
logs = []
ids = {}
toks = {}

def boot(groups):
    rng = np.random.default_rng(1729)
    return np.concatenate([rng.choice(ix,(B,len(ix))) for g in sorted(set(groups))
                           if len(ix:=np.flatnonzero(np.array(groups)==g))],axis=1)

def record(f,group,label,est):
    lo,hi=np.quantile(est[1:],[.025,.975])
    pairs.append([f,group,label,*[round(v,6) for v in (est[0],lo,hi)]])

def suite(f, comparisons):
    path = root/(f if f.endswith('zip') else 'full_eval_results_'+f+'.zip')
    with ZipFile(path) as z:
        m=json.loads(z.read('manifest.json'))
        rows=list(csv.DictReader(io.StringIO(z.read('per_prompt.csv').decode())))
        data=[json.loads(z.read(f'rows/{i:03}.json')) for i in range(len(m['prompts']))]
    keys=[x['id'] for x in m['prompts']]
    assert len(keys)==len(set(keys))
    ids[f]=set(keys)
    toks[f]={tuple(x['prompt_tokens']) for x in m['prompts']}
    sets=[x['dataset'] for x in m['prompts']]
    info={}
    if f=='holdout':
        exact_rows=[x for x in data if x['runs'][full]['tokens']==x['runs'][p]['tokens']]
        elapsed=lambda a: sum(x['runs'][a]['counts']['wall_ms'] for x in exact_rows)
        print('same outputs only',len(exact_rows),elapsed(p)/elapsed(full))
        print('first gaps above 0.03125',[(x['prompt'],x['mismatch'][full]['top1_minus_top2']) for x in data if x['mismatch'].get(full) and x['mismatch'][full]['top1_minus_top2']>.03125])
    for a in m['arms']:
        rr=sorted((x for x in rows if x['arm']==a),key=lambda x:int(x['position']))
        assert [x['prompt'] for x in rr]==keys
        assert [x['prompt'] for x in data]==keys
        mat=np.array([[float(x[k] or 0) for k in ('wall_ms','tokens','draft_forwards','rounds','draft_ms','q_build_ms','verify_ms','prefill_ms')] for x in rr])
        info[a]=mat
        wall,n,q,r,d,build,v,pre=mat.sum(axis=0)
        exact=sum(x['runs'][a]['tokens']==x['runs'][p]['tokens'] for x in data)
        assert exact==sum(x['exact_vs_target']=='True' for x in rr)
        ar.append([f,m['revision'][:8],a,len(keys),int(n),round(wall/n,5),int(q),int(r),round(q/n,6),round(r/n,6),
                   exact,int(sum(mat[:,1]==m['max_new'])),max((float(x['p_top1_minus_top2_at_difference']) for x in rr if x['p_top1_minus_top2_at_difference']),default=''),
                   *[round(x/n,5) for x in (d,build,v,pre)],sum(int(x.get('q_fill_calls') or 0) for x in rr)])
    if f=='200_eagle':
        with ZipFile(root/'eagle3_results.zip') as z:
            e=[json.loads(l) for l in z.open('rows.jsonl')]
        assert [x['prompt'] for x in e]==keys
        def canonical(vals):
            seq=vals['tokens'][:m['max_new']]
            return seq[:next((j+1 for j,t in enumerate(seq) if t in m['eos']),len(seq))]
        for a in ('naive','eagle3','eagle3_mem'):
            vals=[x['runs'][a] for x in e]
            info[a]=np.array([[x['wall_ms'],x['new_tokens']] for x in vals])
            print(a,'>256',sum(x['new_tokens']>256 for x in vals),'vs naive @256',sum(x['runs'][a]['tokens'][:256]==x['runs']['naive']['tokens'][:256] for x in e))
            info[a+'_cap']=np.array([[x['wall_ms'],len(canonical(x))] for x in vals])
        print('eagle vs eagle_mem through EOS or 256',sum(canonical(x['runs']['eagle3'])==canonical(x['runs']['eagle3_mem']) for x in e))
    for a,b in comparisons:
        if a in m['arms'] and b in m['arms']:
            both=[(x['runs'][a],x['runs'][b]) for x in data]
            eq=sum(x['tokens']==y['tokens'] for x,y in both)
            def draft(x):
                return [rd.get('draft') for rd in x['rounds']]
            drafts=sum(draft(x)==draft(y) for x,y in both) if all(x.get('rounds') and y.get('rounds') and 'draft' in x['rounds'][0] and 'draft' in y['rounds'][0] for x,y in both) else ''
            logs.append([f,a,b,len(both),eq,drafts])
    groups={'all':list(range(len(keys)))}
    if f in ['holdout','200_eagle','staged']:
        for g in sorted(set(sets)):
            groups[g]=[i for i,x in enumerate(sets) if x==g]
    if f=='holdout':
        groups.update(math=[i for i,x in enumerate(sets) if x in ('math500','gsm8k')],
                      code=[i for i,x in enumerate(sets) if x in ('mbpp','humaneval')])
    for group,ix in groups.items():
        idx=np.array(ix)
        choices=idx[boot([sets[i] for i in ix])]
        times={}
        def ms(a):
            if a not in times:
                mat=info[a]
                def total(col):
                    return np.r_[col[idx].sum(),col[choices].sum(axis=1)]
                times[a]=total(mat[:,0])/total(mat[:,1])
            return times[a]
        for a,b in comparisons:
            record(f,group,a+' / '+b,ms(a)/ms(b))
        if f=='200_eagle':
            for tag in ['','_cap']:
                record(f,group,'normalized W32 vs EAGLE'+tag,(ms(p)/ms(full))/(ms('naive'+tag)/ms('eagle3'+tag)))
        if f=='staged':
            record(f,group,'tree x online latency ratio',ms(ta)*ms(chain)/(ms(tree)*ms(ca)))
        if f=='placement':
            record(f,group,'stop x corpus latency ratio',ms('fuse_stop+mem_all')*ms('fuse_only')/(ms('fuse_stop')*ms(ta)))

suite('staged',[(chain,tree),(chain,ca),(chain,ta),(tree,ta),(ca,ta),(ta,full),(ta,fake),(fake,ta),('ouro4_hist','ouro4_hist+mem_all'),('ouro4_hist+mem_all',full),(p,full)])
suite('llama_staged',[(chain,tree),(chain,ta),(tree,ta),(ta,full),(p,full)])
suite('placement',[('fuse_only',ta),('fuse_stop','fuse_stop+mem_all'),('ouro16_hist','fuse_only'),(base,'fixed2_stop_w64')])
suite('holdout',[(p,full),(p,base),(base,full),(full,cl),(full,ra)])
suite('long',[(p,full),(base,full)])
suite('200',[('fuse_only',ta),('fp16:fuse_only','fp16:'+ta)])
suite('200_eagle',[(p,full),(base,full),('naive','eagle3'),('eagle3',full),('eagle3','eagle3_mem')])
suite(main,[(p,base),('vanilla_sd','w32_backoff'),('ouro4_hist',base),('fuse_static','fuse_stop')])
suite(related,[(x,base) for x in ['token_recycling','rest','suffix_decoding','hf_assisted','hf_pld']])
for k in ['qwen','code','llama_2','diff','llama','diffmodel','new']:
    suite(k,[(p,base),(base,full)])
for k in ['memory_corpus.zip','memory_corpus_code.zip','memory_corpus_llama.zip']:
    with ZipFile(root/k) as z:
        bank={tuple(x['prompt_tokens']) for x in map(json.loads,z.open('outputs.jsonl'))}
    print(k,'exact holdout prompt matches',len(bank & toks['holdout']))
print('holdout overlaps vs audited suites',[(k,len(ids[k]&ids['holdout']),len(toks[k]&toks['holdout'])) for k in ids if k!='holdout' and (ids[k]&ids['holdout'] or toks[k]&toks['holdout'])])
print('long vs staged overlap',len(toks['long']&toks['staged']))
for name,header,content in [
    ('arms','file,revision,arm,n,tokens,ms_per_token,draft_forwards,rounds,draft_forwards_per_token,rounds_per_token,exact_vs_target,at_cap,max_first_gap,draft_ms_tok,q_build_ms_tok,verify_ms_tok,prefill_ms_tok,q_fill_calls',ar),
    ('paired','file,group,ms_per_token_ratio,estimate,low95,high95',pairs),
    ('agreement','file,arm_a,arm_b,n,identical_outputs,identical_round_drafts',logs)]:
    with open(out/(name+'.csv'),'w',newline='') as fp:
        w=csv.writer(fp)
        w.writerow(header.split(','))
        w.writerows(content)
