"""Order sensitivity under fixed archived drafts. Reset the online store each run."""
import random

from check_replay import count_packets
from experiments_common import archive, documents, output_csv, populated, round_states, seed_docs

def main():
    manifest, rows = archive("placement")
    history = seed_docs("memory_corpus.zip")
    corpus = [x["output_tokens"] for x in documents("memory_corpus.zip")]
    eos = set(manifest["eos"])
    arm = "fuse_only"
    ids = sorted(random.Random(619).sample(range(len(rows)),80))
    counts = []
    for j in range(6):
        order = ids.copy()
        if j:
            random.Random(502+j).shuffle(order)
        store_without = populated(history)
        store_with = populated(history+corpus)
        for position,i in enumerate(order):
            info = manifest["prompts"][i]
            run = rows[i]["runs"][arm]
            calls = [0,0]
            for _,ctx,draft,horizon,hist,recent in round_states(info,run,manifest):
                suffix = [(r,1.5*.75**age) for age,r in enumerate(recent)]
                for k,store in enumerate((store_without,store_with)):
                    sources = [(hist,1.),(store,.75)] + suffix
                    calls[k] += count_packets(ctx,draft,horizon,sources,eos)
            for store in (store_without,store_with):
                store.extend((),run["tokens"])
            counts.append(dict(stream=j,position=position,prompt=info["id"],dataset=info["dataset"],
                               no_corpus=calls[0],with_corpus=calls[1]))
        output_csv("c2_stream_order.csv",counts)
        print("streams",j+1,flush=True)

if __name__ == "__main__":
    main()
