"""Matched CPU placebo and strong decoys. Synthetic token IDs never occur in a draft."""
import random
from experiments_common import archive, documents, output_csv, populated, round_costs, round_states, seed_docs
from check_replay import count_packets

def main():
    m, rows = archive("placement")
    name = "memory_corpus.zip"
    bank = populated(seed_docs(name)+[d["output_tokens"] for d in documents(name)])
    eos = set(m["eos"])
    randomizer = random.Random(117)
    selected = {
        i
        for domain in ("math500","gsm8k")
        for i in randomizer.sample([j for j,p in enumerate(m["prompts"]) if p["dataset"] == domain],40)
    }
    results = []
    for i,(p,r) in enumerate(zip(m["prompts"],rows,strict=True)):
        trace = r["runs"]["fuse_only+mem_all"]
        if i in selected:
            baseline = 0
            results_by_strength = dict.fromkeys(["clean","placebo","half","strong"], 0)
            for _,ctx,draft,horizon,hist,recent in round_states(p,trace,m):
                suffix = [(store,1.5*.75**age) for age,store in enumerate(recent)]
                stores = [(hist,1.),(bank,.75)] + suffix
                baseline += count_packets(ctx,draft,horizon,stores,eos)
                for strength,key in [(None,"clean"),(0.,"placebo"),(.5,"half"),(1.,"strong")]:
                    results_by_strength[key] += round_costs(ctx,draft,horizon,stores,eos,decoy_strength=strength)[0]
            assert results_by_strength["clean"]==results_by_strength["placebo"]==baseline
            assert baseline==trace["counts"]["draft_forwards"]
            results.append(dict(prompt=p["id"],dataset=p["dataset"],**results_by_strength))
        bank.extend((),trace["tokens"])
    output_csv("c2_decoys.csv",results)
    print({k:sum(x[k] for x in results) for k in results_by_strength},flush=True)

if __name__ == "__main__":
    main()
