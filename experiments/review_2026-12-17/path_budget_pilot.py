"""Fixed-horizon path accounting on real archived GPU rows. Run with python -B."""
from collections import Counter
from experiments_common import archive, documents, edges, populated, round_states, seed_docs, output_csv
from check_replay import count_packets


def audit(suite, filename):
    manifest, rows = archive(suite)
    bank = populated(seed_docs(filename) + [d["output_tokens"] for d in documents(filename)])
    cold = populated(seed_docs(filename))
    eos = set(manifest["eos"])
    for info, row in zip(manifest["prompts"], rows, strict=True):
        run = row["runs"]["fuse_only+mem_all"]
        totals = Counter()
        for rnd, ctx, draft, horizon, hist, recent in round_states(info, run, manifest):
            n = len(draft)
            assert 1 <= n <= horizon <= 33 and eos.isdisjoint(draft[:-1])
            assert n == horizon or draft[-1] in eos
            totals["rounds"] += 1
            totals["interior"] += n - 1
            for tag, store in (("warm", bank), ("cold", cold)):
                src = [(hist, 1.), (store, .75)] + [(s, 1.5*.75**i) for i,s in enumerate(recent)]
                missing = filtered = 0
                for i,t in enumerate(draft[:-1]):
                    scores = edges((ctx + draft[:i])[-4:], src)
                    if t not in scores:
                        missing += 1
                    elif t not in dict(scores.most_common(6)):
                        filtered += 1
                calls = count_packets(ctx, draft, horizon, src, eos)
                if tag == "warm":
                    assert calls == rnd["q_packets"], (suite, row["prompt"], calls, rnd["q_packets"])
                floor = 1 + missing + filtered
                assert calls >= floor
                for k,v in (("calls", calls), ("missing", missing), ("filtered", filtered),
                            ("floor", floor), ("extra", calls - floor)):
                    totals[tag + "_" + k] += v
        assert totals["warm_calls"] == run["counts"]["draft_forwards"]
        for store in (bank,cold):
            store.extend((), run["tokens"])
        yield dict(suite=suite, prompt=row["prompt"], **totals)


if __name__ == "__main__":
    combined = []
    for suite, filename in [("placement","memory_corpus.zip"), ("llamagrid","memory_corpus_llama.zip")]:
        data = list(audit(suite, filename))
        print(suite, len(data), {k:sum(d[k] for d in data) for k in data[0] if k not in ("suite","prompt")}, flush=True)
        combined.extend(data)
    output_csv("path_budget_pilot.csv", combined)
