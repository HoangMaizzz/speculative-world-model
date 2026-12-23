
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
out=[]
WID=(8,16,32,64)
for prompt,row in zip(manifest["prompts"],rows):
    run=row["runs"][arm]; T=Counter()
    for rnd,ctx,draft,H,hist,recent in round_states(prompt,run,manifest):
        n=len(draft)
        suf=[(s,1.5*.75**i) for i,s in enumerate(recent)]
        J={}
        for c,bank in (("0",cold),("1",warm)):
            for s in ("0","1"):
                src=[(hist,1.),(bank,.75)]+(suf if s=="1" else [])
                f=make(ctx,draft,H,src,None,WID); r=[f(i) for i in range(n)]
                for w in WID: J[f"w{w}c{c}s{s}"]=[x[w] for x in r]
        for mode in ("shuffle","swap12"):
            f=make(ctx,draft,H,[(hist,1.),(warm,.75)]+suf,mode,(32,)); J[mode]=[f(i)[32] for i in range(n)]
        T["rounds"]+=1; T["logged_q"]+=rnd["q_packets"]
        T["match"]+= walk(J["w32c1s1"],n)==rnd["q_packets"]
        for k,v in J.items():
            T["q_"+k]+=walk(v,n)
            T["pairs"]+=n-1; T["mono_viol"]+=sum(b<a for a,b in zip(v,v[1:]))
        for a,b in ((8,16),(16,32),(32,64)):
            T["width_viol"]+=sum(y<x for x,y in zip(J[f"w{a}c1s1"],J[f"w{b}c1s1"]))
        for tag,A,B in (("corp","w32c0s1","w32c1s1"),("corp_rev","w32c1s1","w32c0s1"),("suf","w32c1s0","w32c1s1"),("width","w16c1s1","w32c1s1"),("rank","w32c1s1","shuffle")):
            A,B=J[A],J[B]; V=[0]*(n+1)
            for i in range(n-1,-1,-1): V[i]=1+V[A[i]]
            i=0
            while i<n:
                a,b=A[i],B[i]; g=V[a]-V[b]
                T[tag+"_steps"]+=1
                if b>a: T[tag+"_longer"]+=1; T[tag+"_longer0"]+=g==0; T[tag+"_long_neg"]+=g<0; T[tag+"_extra_tok"]+=b-a
                if b<a: T[tag+"_shorter"]+=1; T[tag+"_shorter0"]+=g==0; T[tag+"_harm_gt1"]+=g<-1; T[tag+"_lost_tok"]+=a-b
                T[tag+"_saved"]+=max(g,0); T[tag+"_lost"]+=max(-g,0); i=b
        T["tok"]+=n
        F=[max(J["w32c0s1"][i],J["w32c1s1"][i]) for i in range(n)]
        V=[0]*(n+1)
        for i in range(n-1,-1,-1): V[i]=1+min(V[J["w32c0s1"][i]],V[J["w32c1s1"][i]])
        T["q_greedy"]+=walk(F,n); T["q_dp"]+=V[0]; T["greedy_subopt"]+=walk(F,n)!=V[0]
    out.append(dict(prompt=row["prompt"],**T))
    for b in (cold,warm): b.extend((),run["tokens"])
F=sorted(set().union(*out)-{"prompt"})
with (OUT/f"ext_{suite}.csv").open("w",newline="") as fh:
    w=csv.DictWriter(fh,["prompt"]+F,restval=0); w.writeheader(); w.writerows(out)
print("done",suite)
