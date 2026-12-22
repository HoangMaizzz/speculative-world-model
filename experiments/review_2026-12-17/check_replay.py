"""Independent W32 packet counter for the archived Qwen placement runs.
Run from any directory with Python 3.10+. Reads only JSON in local archives.
Policy reference: HoangMaizzz/speculative-world-model, aafc8513,
scripts/retrieval_tree_policy.py, retrieval_alignment_core.py and memory_replay.py.
"""
from pathlib import Path
from zipfile import ZipFile
from collections import Counter, deque
import csv, heapq, json
OUT = Path(__file__).resolve().parent
ROOT = OUT.parent

class Store:
    def __init__(self):
        self.d, self.memo = {}, {}

    def extend(self, prefix, tokens):
        past = tuple(prefix[-4:])
        for t in tokens:
            for n in range(1, len(past)+1):
                key = past[-n:]
                if key not in self.d:
                    self.d[key] = Counter()
                self.d[key][t] += 1
                self.memo.pop(key, None)
            past = past[-3:] + (t,)

    def scores(self, key):
        if key not in self.memo:
            hist = self.d[key]
            self.memo[key] = [(t, count/(1+hist.total())) for t,count in hist.most_common(8)]
        return self.memo[key]

def count_packets(ctx, draft, limit, stores, eos):
    i = calls = 0
    while i < len(draft):
        heap = []
        def grow(path, prob):
            weights = Counter()
            key = (ctx + draft[:i] + path)[-4:]
            for s,w in stores:
                k = key
                while k and k not in s.d:
                    k = k[1:]
                if not k:
                    continue
                factor = w * 4**len(k)
                for token,p in s.scores(k):
                    weights[token] += factor*p
                if len(k)>1:
                    for token,p in s.scores(k[1:]):
                        weights[token] += factor*.35*p
            den = weights.total()
            for token,v in weights.most_common(6):
                heapq.heappush(heap, (-prob*v/den,path+(token,)))
        budget = limit-i-1
        j = i
        if budget>0:
            grow((),1.)
        for _ in range(32):
            if not heap or j+1 >= len(draft) or draft[j] in eos:
                break
            val,path = heapq.heappop(heap)
            if path == draft[i:j+1]:
                j += 1
            if len(path)<budget:
                grow(path,-val*.85)
        i = j+1
        calls += 1
    return calls

def run(m, rows, source_arm, docs):
    bank = Store()
    for doc in docs:
        bank.extend((),doc)
    eos = set(m['eos'])
    for info,r in zip(m['prompts'],rows,strict=True):
        assert r['prompt']==info['id']
        result = r['runs'][source_arm]
        hist = Store()
        ctx = tuple(info['prompt_tokens'])
        hist.extend((),ctx)
        recent = deque(maxlen=4)
        calls = 0
        same = 0
        for rd in result['rounds']:
            assert len(ctx) == len(info['prompt_tokens'])+rd['offset']
            d = tuple(rd['draft'])
            sources = [(hist,1.),(bank,.75)]+[(s,1.5*.75**age) for age,s in enumerate(reversed(recent))]
            cnt = count_packets(ctx[-4:], d, min(m['draft_length'],m['max_new']-rd['offset']),sources,eos)
            calls += cnt
            same += cnt == rd['q_packets']
            cut = rd['main_accepted']+1
            tail = d[cut:]
            tail = tail[:next((j for j,v in enumerate(tail) if v in eos),len(tail))]
            if tail:
                suffix = Store()
                suffix.extend(ctx+d[:cut],tail)
                recent.append(suffix)
            hist.extend(ctx,rd['emitted'])
            ctx += tuple(rd['emitted'])
        bank.extend((),result['tokens'])
        yield calls, same

def main():
    with ZipFile(ROOT/'full_eval_results_placement.zip') as z:
        m = json.loads(z.read('manifest.json'))
        rows = [json.loads(z.read(f'rows/{i:03}.json')) for i in range(len(m['prompts']))]
    with ZipFile(ROOT/'output'/'retrieval_alignment_kaggle_input.zip') as z:
        seeds = []
        used = Counter()
        for item in json.loads(z.read('retrieval_alignment_data.json'))['corpus']:
            domain = item['id'].split(':')[0]
            if used[domain]<8:
                seeds.append(item['token_ids'])
                used[domain] += 1
    with ZipFile(ROOT/'memory_corpus.zip') as z:
        docs = [x['output_tokens'] for x in map(json.loads,z.open('outputs.jsonl'))
                if x['dataset'] in ('gsm8k_train','math_train')]
    assert len(seeds)==16 and len(docs)==3000
    with open(OUT/'replay.csv','w',newline='') as fp:
        writer = csv.writer(fp)
        writer.writerow(['trace','destination','prompt','replayed_q','observed_q','same_packet_counts_vs_trace','trace_rounds'])
        for policy in ('fuse_only','fuse_stop'):
            for src,dst in [('', '+mem_all'),('+mem_all','+mem_all'),('',''),('+mem_all','')]:
                a,b = policy+src, policy+dst
                pred = list(run(m,rows,a,seeds+(docs if dst else [])))
                actual = [r['runs'][b]['counts']['draft_forwards'] for r in rows]
                for r,(v,same),y in zip(rows,pred,actual,strict=True):
                    writer.writerow([a,b,r['prompt'],v,y,same,len(r['runs'][a]['rounds'])])
                diff = [v-y for (v,_),y in zip(pred,actual)]
                print(a,b,sum(v for v,_ in pred),sum(actual),diff.count(0),sum(map(abs,diff)),min(diff),max(diff),flush=True)
                fp.flush()

if __name__=='__main__':
    main()
