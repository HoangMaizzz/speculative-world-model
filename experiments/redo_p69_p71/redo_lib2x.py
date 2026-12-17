
import sys, json, itertools, time
C = "/root/claude-science-work/claude-042486f3/.cache"
sys.path.insert(0, C)
import b1lib as L
import redo_lib as RL

def exhaustive(job):
    name, rows = job
    man, seeds, docs, corpus, data = L.setup(name)
    want = {r["i"]: r for r in rows}; base = L.Index(); out = []
    for d in seeds: base.append((), d)   # same base as run_selection: seeds + earlier outputs
    for i, ex in enumerate(data):
        if i in want:
            r = want[i]; ten = r["greedy_set"][:10]
            best = min((RL.count_prompt(man, ex, RL.Merged(base, RL.doc_index([docs[j] for j in s]))), s)
                       for s in itertools.combinations(ten, 3))
            g3 = RL.count_prompt(man, ex, RL.Merged(base, RL.doc_index([docs[j] for j in ten[:3]])))
            assert g3 == r["greedy_3"], (i, g3, r["greedy_3"])
            out.append(dict(i=i, none=r["none"], greedy_3=r["greedy_3"], exh_3=best[0], exh_set=list(best[1])))
            print(name, i, r["greedy_3"], best[0], flush=True)
        base.append((), ex["y"])
    return out
