"""Numerical property test and cross-arm checks for fixed and adaptive horizons."""
from collections import Counter
import json

import numpy as np

from check_replay import OUT, run
from experiments_common import archive, documents, output_csv, seed_docs

class ToyAttention:
    """Two causal attention layers with absolute positions and an LM head."""
    def __init__(self, rng):
        scale = 8 ** -.5
        self.emb = rng.normal(size=(13, 8))
        self.pos = rng.normal(size=(64, 8)) * .3
        self.layers = rng.normal(size=(2, 4, 8, 8)) * scale
        self.head = rng.normal(size=(8, 13)) * scale

    def evaluate(self, seq, positions, mask):
        x = self.emb[np.asarray(seq)] + self.pos[np.asarray(positions)]
        for q, k, v, proj in self.layers:
            scores = (x @ q) @ (x @ k).T / np.sqrt(x.shape[-1])
            scores = np.where(mask, scores, -np.inf)
            weights = np.exp(scores - scores.max(axis=1, keepdims=True))
            x = np.tanh(x + ((weights @ (x @ v)) / weights.sum(axis=1, keepdims=True)) @ proj)
        return x @ self.head

    def next_logits(self, prefix):
        n = len(prefix)
        return self.evaluate(prefix, np.arange(n), np.tri(n, dtype=bool))[-1]

    def packed(self, prefix, paths, mask_error=False, position_error=False):
        l = len(prefix)
        tokens = prefix + [path[-1] for path in paths]
        pos = list(range(l)) + [l+len(path)-1 for path in paths]
        if position_error and paths:
            pos[-1] += 1
        mask = np.zeros((len(tokens), len(tokens)), dtype=bool)
        mask[:l,:l] = np.tri(l,dtype=bool)
        mask[l:,:l] = True
        for i,p in enumerate(paths):
            for j,q in enumerate(paths):
                mask[l+i,l+j] = p[:len(q)] == q or (mask_error and j<=i)
        values = self.evaluate(tokens,pos,mask)
        return {():values[l-1], **{p:values[l+i] for i,p in enumerate(paths)}}

def matrix_property():
    rng = np.random.default_rng(612)
    eos = 0
    result = Counter()
    n = 0
    largest = 0.
    for _ in range(128):
        q = ToyAttention(rng)
        prefix = [int(t) for t in rng.integers(1,13,size=4)]
        oracle = []
        for _ in range(12):
            nxt = int(q.next_logits(prefix + oracle).argmax())
            oracle.append(nxt)
            if nxt == eos:
                break
        for cover in [0,1,3,7]:
            emitted = []
            while len(emitted) < len(oracle):
                ctx = prefix + emitted
                expected = oracle[len(emitted):]
                paths = {tuple(expected[:d]) for d in range(1,min(len(expected),cover)+1)}
                if cover:
                    for _ in range(5):
                        branch = [int(t) for t in rng.integers(0,13,size=3)]
                        paths.update(tuple(branch[:d]) for d in range(1,4))
                paths = sorted(paths)
                rng.shuffle(paths)
                scores = q.packed(ctx, paths)
                if paths:
                    wrong_mask = q.packed(ctx,paths,mask_error=True)
                    wrong_pos = q.packed(ctx,paths,position_error=True)
                    result["mask_mutations_detected"] += any(
                        not np.allclose(scores[p],wrong_mask[p],atol=1e-11,rtol=0) for p in paths
                    )
                    result["position_mutations_detected"] += any(
                        not np.allclose(scores[p],wrong_pos[p],atol=1e-11,rtol=0) for p in paths
                    )
                    result["nonempty_packets"] += 1
                for path, logits in scores.items():
                    gold = q.next_logits(ctx + list(path))
                    largest = max(largest,float(np.max(np.abs(gold - logits))))
                    assert np.allclose(gold,logits,atol=1e-11,rtol=0)
                    n += 1
                path = ()
                while len(emitted) < len(oracle):
                    token = int(scores[path].argmax())
                    emitted.append(token)
                    path += (token,)
                    if token == eos or path not in scores:
                        break
                result["packets"] += 1
            assert emitted == oracle
            result["generations"] += 1
    return {**result, "compared_logits_rows":n, "max_logit_error":largest}

def pair_replay(suite, name, src, dst, src_has_corpus, dst_has_corpus):
    m, rows = archive(suite)
    seeds = seed_docs(name)
    docs = [d["output_tokens"] for d in documents(name)]
    a = list(run(m, rows, src, seeds + (docs if src_has_corpus else [])))
    b = list(run(m, rows, src, seeds + (docs if dst_has_corpus else []))) if src_has_corpus != dst_has_corpus else a
    detail = []
    for row, (factual, match), (cv, _) in zip(rows, a, b, strict=True):
        u = row["runs"][src]
        v = row["runs"][dst]
        us = {r["offset"]:r["draft"] for r in u["rounds"]}
        vs = {r["offset"]:r["draft"] for r in v["rounds"]}
        common_starts = us.keys() & vs.keys()
        common_prefix = [
            k for k in common_starts if u["tokens"][:k] == v["tokens"][:k]
        ]
        detail.append(dict(suite=suite, trace=src, destination=dst, prompt=row["prompt"],
                           factual=factual, matched_factual_rounds=match, gpu_src=u["counts"]["draft_forwards"],
                           replay=cv, gpu_dst=v["counts"]["draft_forwards"], same_output=u["tokens"]==v["tokens"],
                           source_rounds=len(us), dest_rounds=len(vs), common_prefix_starts=len(common_prefix),
                           same_draft_at_matched_prefix=sum(us[k]==vs[k] for k in common_prefix),
                           same_shared_draft_tokens=sum(
                               us[k][:min(len(us[k]),len(vs[k]))]==vs[k][:min(len(us[k]),len(vs[k]))]
                               for k in common_prefix),
                           first_source_draft=len(us[0]), first_dest_draft=len(vs[0])))
    return detail

def main():
    result = matrix_property()
    (OUT / "c1_attention.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print("attention property",result,flush=True)
    detail = []
    for suite,name,a,b,src_has,dst_has in [
        ("200","memory_corpus.zip","fuse_only","fuse_only+mem_all",False,True),
        ("200","memory_corpus.zip","fp16:fuse_only","fp16:fuse_only+mem_all",False,True),
        ("llama_staged","memory_corpus_llama.zip","fuse_only+mem_all","fuse_only+mem_all",True,True),
        ("placement","memory_corpus.zip","fuse_only","fuse_only+mem_all",False,True),
        ("placement","memory_corpus.zip","fuse_stop","fuse_stop+mem_all",False,True),
    ]:
        rows = pair_replay(suite,name,a,b,src_has,dst_has)
        print(suite,a,b,{k:sum(r[k] for r in rows) for k in ["factual","gpu_src","matched_factual_rounds","source_rounds","replay","gpu_dst"]},flush=True)
        detail.extend(rows)
        output_csv("c1_new_replay.csv",detail)

if __name__ == "__main__":
    main()
