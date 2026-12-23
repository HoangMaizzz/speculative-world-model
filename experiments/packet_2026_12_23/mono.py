
import csv, heapq, random, sys
from collections import Counter
from functools import cache
from experiments_common import OUT, archive, documents, edges, populated, round_states, seed_docs
suite, filename, arm = sys.argv[1:4]
manifest, rows = archive(suite)
seeds = seed_docs(filename)
cold = populated(seeds); warm = populated(seeds+[d["output_tokens"] for d in documents(filename)])
eos=set(manifest["eos"])
def kids(ctxkey, src, mode):
    w = edges(ctxkey, src); top = w.most_common(6); tot = w.total()
    if mode and len(top)>1:
        vals=[v for _,v in top]
        if mode=="shuffle": random.Random(hash(ctxkey)).shuffle(vals)
        else: vals[0],vals[1]=vals[1],vals[0]
        top=sorted(zip([t for t,_ in top],vals),key=lambda x:-x[1])
    return [(t,v,tot) for t,v in top]
def make(ctx, draft, H, src, mode, widths):
    ch=cache(lambda k: kids(k,src,mode))
    def jumps(start):
        """end position for every width, one pass"""
        prefix=(ctx+draft[:start])[-4:]; depth=H-start-1; q=[]
        def expand(path,score):
            for t,w,tot in ch((prefix+path)[-4:]): heapq.heappush(q,(-score*w/tot,path+(t,)))
        if depth>0: expand((),1.0)
        j=start; res={}; n=0; done=False
        for n in range(1,max(widths)+1):
            if not done:
                if not q or j+1>=len(draft) or draft[j] in eos: done=True
                else:
                    neg,path=heapq.heappop(q)
                    if path==draft[start:j+1]: j+=1
                    if len(path)<depth: expand(path,-neg*.85)
            if n in widths: res[n]=j+1
        return res
    return jumps
def walk(J,n):
    i=c=0
    while i<n: i=J[i]; c+=1
    return c

from fractions import Fraction as Fr
def exact_jump(ctx,draft,H,src,mode,W,start):
    prefix=(ctx+draft[:start])[-4:]; depth=H-start-1; q=[]
    def expand(path,score):
        for t,w,tot in kids((prefix+path)[-4:],src,mode): heapq.heappush(q,(-score*Fr(w)/Fr(tot),path+(t,)))
    if depth>0: expand((),Fr(1))
    j=start
    for _ in range(W):
        if not q or j+1>=len(draft) or draft[j] in eos: break
        neg,path=heapq.heappop(q)
        if path==draft[start:j+1]: j+=1
        if len(path)<depth: expand(path,-neg*Fr(17,20))
    return j+1
WID=(8,16,32,64); found=0; still=0; pairs=0
for prompt,row in zip(manifest["prompts"],rows):
    run=row["runs"][arm]
    for rnd,ctx,draft,H,hist,recent in round_states(prompt,run,manifest):
        n=len(draft); suf=[(s,1.5*.75**i) for i,s in enumerate(recent)]
        L=[(c,s,None) for c in (0,1) for s in (0,1)]+[(1,1,"shuffle"),(1,1,"swap12")]
        for c,s,mode in L:
            S=[(hist,1.),((cold,warm)[c],.75)]+(suf if s else [])
            wid=WID if mode is None else (32,)
            f=make(ctx,draft,H,S,mode,wid); r=[f(i) for i in range(n)]
            for w in wid:
                for i in range(n-1):
                    pairs+=1
                    if r[i+1][w]<r[i][w]:
                        a,b=exact_jump(ctx,draft,H,S,mode,w,i),exact_jump(ctx,draft,H,S,mode,w,i+1)
                        found+=1; still+=b<a
                        print("viol",row["prompt"],"corpus",c,"suffix",s,mode,"W",w,"i",i,"float",r[i][w],r[i+1][w],"exact",a,b,flush=True)
    for b in (cold,warm): b.extend((),run["tokens"])
print("pairs",pairs,"float violations",found,"exact violations",still)
