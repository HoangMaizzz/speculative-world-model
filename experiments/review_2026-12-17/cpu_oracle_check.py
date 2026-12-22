"""Check how much of the token oracle's gain comes from packet boundary freedom."""
import random
from experiments_common import archive, documents, output_csv, populated, round_costs, round_states, seed_docs

def main():
    m, rows = archive("placement")
    filename = "memory_corpus.zip"
    bank = populated(seed_docs(filename) + [d["output_tokens"] for d in documents(filename)])
    eos = set(m["eos"])
    selected = set(random.Random(721).sample(range(len(rows)),60))
    summaries = []
    for i,(p,r) in enumerate(zip(m["prompts"],rows,strict=True)):
        trace = r["runs"]["fuse_only+mem_all"]
        if i in selected:
            total = [0,0,0]
            for _,ctx,draft,horizon,hist,recent in round_states(p,trace,m):
                sources = [(hist,1.),(bank,.75)] + [(s,1.5*.75**age) for age,s in enumerate(recent)]
                vals = round_costs(ctx,draft,horizon,sources,eos,("production","maximal","oracle"))
                assert vals[2]<=min(vals[0],vals[1])
                for k,v in enumerate(vals):
                    total[k] += v
            assert total[0]==trace["counts"]["draft_forwards"]
            summaries.append(dict(prompt=p["id"],dataset=p["dataset"],production=total[0],
                                  longest_path=total[1],dynamic_program=total[2]))
        bank.extend((),trace["tokens"])
    output_csv("c2_oracle_packet_check.csv",summaries)
    print([sum(r[k] for r in summaries) for k in ("production","longest_path","dynamic_program")],flush=True)

if __name__ == "__main__":
    main()
