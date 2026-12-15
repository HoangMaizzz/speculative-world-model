"""Pack and walk the drafter retrieval tree."""
from collections import Counter
from heapq import heappop, heappush
from time import perf_counter

import torch


def tree(ctx, sources, budget, depth, other_mass=0.):
    nodes = set()
    todo = []
    def expand(path, mass):
        key = (ctx+path)[-4:]
        weights = Counter()
        for idx, prior in sources:
            n,hits = idx.hits(key)
            factor = prior * (4**n)
            for token, prob in hits:
                weights[token] += factor*prob
        total = sum(weights.values())
        if total:
            for token,w in weights.most_common(6):
                heappush(todo, (-mass*w/(total+other_mass), path+(token,)))
    if depth:
        expand((),1.)
    while todo and len(nodes)<budget:
        neg, path = heappop(todo)
        nodes.add(path)
        if len(path)<depth and len(nodes)<budget:
            expand(path,-neg*.85)
    return nodes


def decode(m, kv, ctx, limit, eos, sources, width, counts, collect=False, *, policy=None, profile=None):
    generated=[]
    winning_rows=[]
    while len(generated)<limit:
        remaining=limit-len(generated)
        query=ctx+generated
        size=kv.get_seq_length()
        start=len(generated)
        if profile is not None:
            profile.begin(size, width)
        if policy is None:
            candidates=tree(tuple(query[-4:]),sources,width,remaining-1) if width else ()
        else:
            candidates=policy.build(tuple(query[-8:]),sources,remaining-1,size,counts)
        paths=sorted(candidates,key=lambda p:(len(p),p))
        if profile is not None:
            profile.mark("tree")
        path_id={p:i+1 for i,p in enumerate(paths)}
        ids=[query[-1]]+[p[-1] for p in paths]
        args={}
        if paths:
            mask=torch.zeros((len(ids),size+len(ids)),dtype=m.dtype)
            mask[:,size:]=torch.finfo(m.dtype).min
            mask[:,size]=0
            for j,p in enumerate(paths,1):
                for k in range(1,len(p)+1):
                    mask[j,size+path_id[p[:k]]]=0
            args['attention_mask']=mask[None,None].to(m.device)
            args['position_ids']=torch.tensor([[size]+[size+len(p) for p in paths]],device=m.device)
        input_ids=torch.tensor([ids],device=m.device)
        if profile is not None:
            profile.mark("pack")
        logits=m(input_ids=input_ids,past_key_values=kv,
                    use_cache=True,**args).logits[0]
        predicted=logits.argmax(-1).tolist()
        if profile is not None:
            profile.mark("q_and_argmax")
        if counts is not None:
            counts.update(draft_forwards=1,tree_forwards=int(bool(paths)),tree_nodes=len(paths))
        keep=[0]
        path=()
        idx=0
        finished=False
        while True:
            token=predicted[idx]
            generated.append(token)
            if collect:
                winning_rows.append(logits[idx])
            if token in eos or len(generated)==limit:
                finished=True
                break
            path=path+(token,)
            if path not in path_id:
                break
            idx=path_id[path]
            keep.append(idx)
        if profile is not None:
            profile.mark("greedy_walk")
        gather=keep!=list(range(len(keep)))
        if paths:
            if gather:
                indices=torch.tensor([size+j for j in keep],device=m.device)
                for cache in (kv.key_cache,kv.value_cache):
                    for layer in cache:
                        layer[:,:,size:size+len(keep)].copy_(layer.index_select(2,indices))
            kv.crop(size+len(keep))
        if profile is not None:
            profile.mark("kv_gather_crop", sync=True)
        if counts is not None:
            counts.update(q_zero_hit=bool(paths) and len(keep)==1, q_used_nodes=len(keep)-1,
                          q_kv_gathers=gather)
            if policy is not None:
                counts[f"q_actual_nodes_{len(paths)}"]+=1
        if policy is not None and policy.harvest:
            started=perf_counter()
            policy.observe(tuple(query[-8:]),paths,predicted,keep,start,len(generated),counts)
            counts["q_harvest_ms"]+=1000*(perf_counter()-started)
        if profile is not None:
            profile.finish(len(paths),len(generated)-start,gather)
        if finished:
            return generated, winning_rows
    return generated, winning_rows
