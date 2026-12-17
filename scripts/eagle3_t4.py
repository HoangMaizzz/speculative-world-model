"""EAGLE-3 on Kaggle T4 x2 (task 5, predictions P50-P54): Llama-3.1-8B-Instruct with the official EAGLE-3 head.

Runs inside its own venv with the official EAGLE code (SafeAILab/EAGLE at a pinned commit, torch 2.6.0,
transformers 4.53.1), on the exact prompts of the `eagle_ref` suite (read from its results ZIP, so prompt tokens and
the chat template are the ones our method ran on in the same notebook). Three arms per prompt, in a Williams order:

  naive        the target alone, EAGLE's naivegenerate (same KV code as EAGLE-3, so speedups compare like for like)
  eagle3       EaModel.eagenerate, defaults of the official code (total_token 60, depth 7, top_k 10), greedy
  eagle3_mem   eagle3 plus one retrieved continuation (<= 10 tokens) added to every draft tree as a branch from the
               root (scripts/eagle_memory.py). Sources: this request so far (weight 1.0), the Llama memory corpus
               (0.75), this arm's earlier outputs (0.75); keys of 2-4 tokens. The target verifies it in the same
               forward, so the output stays the target's greedy output.

Logged per prompt and arm: wall time, head time (topK_genrate, memory retrieval excluded), retrieval time, verify time
(tree_decoding), rounds, accepted tokens per round, which path won (memory branch or EAGLE's tree), output tokens.
Timings are CUDA-synchronised. Results: rows.jsonl (resumable) and eagle3_results.json (summary, finished flag).
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import sys
from time import perf_counter
from zipfile import ZipFile

import numpy as np

ARMS = ("naive", "eagle3", "eagle3_mem")
EAGLE_HEAD = "yuhuili/EAGLE3-LLaMA3.1-Instruct-8B"
TARGET = "meta-llama/Llama-3.1-8B-Instruct"
CHAIN, CORPUS_WEIGHT, OUTPUT_WEIGHT = 10, 0.75, 0.75


def williams(n):
    first, low, high = [0], 1, n - 1
    while len(first) < n:
        first.append(low)
        low += 1
        if len(first) < n:
            first.append(high)
            high -= 1
    rows = [[(x + r) % n for x in first] for r in range(n)]
    return rows if n % 2 == 0 else rows + [row[::-1] for row in rows]


def arm_order(index, arms=ARMS):
    arms = list(arms)
    Random("eagle3-t4-v1").shuffle(arms)
    rows = williams(len(arms))
    return [arms[j] for j in rows[index % len(rows)]]


class Probe:
    """Wraps EAGLE's draft, verify and posterior steps: timing, and the memory branch for eagle3_mem."""

    def __init__(self, model, ea_module, sync, corpus_memory, output_memory, chain=CHAIN):
        from eagle_memory import NgramMemory, append_chain, retrieve_chain

        self.model, self.sync = model, sync
        self.corpus, self.outputs, self.chain = corpus_memory, output_memory, chain
        self.NgramMemory, self.append_chain, self.retrieve_chain = NgramMemory, append_chain, retrieve_chain
        self.memory_on = False
        self.reset()
        topk, decode, posterior = model.ea_layer.topK_genrate, ea_module.tree_decoding, ea_module.evaluate_posterior

        def draft(hidden_states, input_ids, head, logits_processor):
            start = self.clock()
            out = topk(hidden_states, input_ids, head, logits_processor)
            self.head_ms += self.clock() - start
            self.head_calls += 1
            self.mem_row = None
            if not self.memory_on:
                return out
            start = self.clock()
            ctx = input_ids[0].tolist()
            self.history.add(ctx, start=self.indexed)
            self.indexed = len(ctx)
            tokens = self.retrieve_chain([(self.history, 1.), (self.corpus, CORPUS_WEIGHT),
                                          (self.outputs, OUTPUT_WEIGHT)], ctx, self.chain)
            draft_tokens, indices, mask, positions, row = self.append_chain(*out, tokens)
            self.mem_row, self.chain_tokens = row, self.chain_tokens + len(tokens)
            self.memory_ms += self.clock() - start
            return draft_tokens, indices, mask, positions

        def verify(*args, **kwargs):
            start = self.clock()
            out = decode(*args, **kwargs)
            self.verify_ms += self.clock() - start
            return out

        def choose(logits, candidates, logits_processor):
            best, accept, sample_p = posterior(logits, candidates, logits_processor)
            self.accepts.append(int(accept))
            if self.mem_row is not None:
                self.mem_rounds += 1
                if int(best) == self.mem_row:
                    self.mem_wins += 1
            return best, accept, sample_p

        model.ea_layer.topK_genrate = draft
        ea_module.tree_decoding = verify
        ea_module.evaluate_posterior = choose

    def clock(self):
        self.sync()
        return perf_counter() * 1000

    def reset(self, context=()):
        self.history, self.indexed = self.NgramMemory(), 0
        self.head_ms = self.verify_ms = self.memory_ms = 0.
        self.head_calls = self.mem_rounds = self.mem_wins = self.chain_tokens = 0
        self.accepts, self.mem_row = [], None

    def counts(self):
        return dict(head_ms=self.head_ms, verify_ms=self.verify_ms, memory_ms=self.memory_ms,
                    head_calls=self.head_calls, rounds=len(self.accepts), accepted=sum(a + 1 for a in self.accepts),
                    mem_rounds=self.mem_rounds, mem_wins=self.mem_wins, chain_tokens=self.chain_tokens)


def generate(model, probe, arm, prompt, max_new, sync, torch):
    probe.reset()
    probe.memory_on = arm == "eagle3_mem"
    ids = torch.tensor([prompt], device=model.base_model.model.layers[0].self_attn.q_proj.weight.device)
    sync()
    start = perf_counter()
    if arm == "naive":
        out, new, rounds = model.naivegenerate(ids, temperature=0., max_new_tokens=max_new, log=True, is_llama3=True)
    else:
        out, new, rounds = model.eagenerate(ids, temperature=0., max_new_tokens=max_new, log=True, is_llama3=True)
    sync()
    wall = (perf_counter() - start) * 1000
    tokens = out[0, len(prompt):].tolist()
    return dict(tokens=tokens, wall_ms=wall, new_tokens=int(new), loop_rounds=int(rounds) + 1, **probe.counts())


def same_prefix(a, b, limit):
    k = min(len(a), len(b), limit)
    return a[:k] == b[:k]


def paired_ratio(num, den, seed=0, reps=4000):
    """Ratio of per-token totals (num arm time / den arm time), with a paired bootstrap over prompts."""
    num, den = np.asarray(num, dtype=float), np.asarray(den, dtype=float)
    point = num[:, 0].sum() / num[:, 1].sum() / (den[:, 0].sum() / den[:, 1].sum())
    rng, draws = np.random.default_rng(seed), []
    for _ in range(reps):
        i = rng.integers(0, len(num), len(num))
        draws.append(num[i, 0].sum() / num[i, 1].sum() / (den[i, 0].sum() / den[i, 1].sum()))
    return dict(ratio=round(float(point), 4), ci95=[round(float(q), 4) for q in np.quantile(draws, [.025, .975])])


def summarize(rows, reference, max_new):
    out = dict(prompts=len(rows), arms={}, pairs={})
    for arm in ARMS:
        rs = [r["runs"][arm] for r in rows]
        tok = sum(r["new_tokens"] for r in rs)
        rounds = sum(r["rounds"] for r in rs)
        out["arms"][arm] = dict(
            new_tokens=tok, ms_per_token=sum(r["wall_ms"] for r in rs) / tok,
            head_ms_per_token=sum(r["head_ms"] for r in rs) / tok, verify_ms_per_token=sum(r["verify_ms"] for r in rs) / tok,
            memory_ms_per_token=sum(r["memory_ms"] for r in rs) / tok,
            head_share=sum(r["head_ms"] for r in rs) / sum(r["wall_ms"] for r in rs),
            rounds_per_token=rounds / tok if arm != "naive" else 1.,
            tokens_per_round=(sum(r["accepted"] for r in rs) / rounds) if rounds else None,
            exact_vs_naive=sum(same_prefix(r["runs"][arm]["tokens"], r["runs"]["naive"]["tokens"], max_new) for r in rows),
            exact_vs_our_target=sum(same_prefix(r["runs"][arm]["tokens"], reference[r["prompt"]], max_new)
                                    for r in rows if r["prompt"] in reference),
            mem_rounds=sum(r["mem_rounds"] for r in rs), mem_wins=sum(r["mem_wins"] for r in rs),
            chain_tokens_per_round=(sum(r["chain_tokens"] for r in rs) / max(1, sum(r["mem_rounds"] for r in rs))))
    out["arms"]["eagle3_mem"]["exact_vs_eagle3"] = sum(
        same_prefix(r["runs"]["eagle3_mem"]["tokens"], r["runs"]["eagle3"]["tokens"], max_new) for r in rows)
    times = {arm: [(r["runs"][arm]["wall_ms"], r["runs"][arm]["new_tokens"]) for r in rows] for arm in ARMS}
    for a, b in (("naive", "eagle3"), ("eagle3", "eagle3_mem"), ("naive", "eagle3_mem")):
        out["pairs"][f"{a}_over_{b}"] = paired_ratio(times[a], times[b])
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eagle-src", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, required=True, help="results ZIP of the eagle_ref suite")
    parser.add_argument("--bundle", type=Path, required=True, help="the llama/math memory_corpus.zip")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--hours", type=float, default=10.)
    parser.add_argument("--limit", type=int, default=None, help="first n prompts only (smoke runs)")
    parser.add_argument("--max-new", type=int, default=256)
    parser.add_argument("--base", default=None, help="local base model folder (tests); default: download TARGET")
    parser.add_argument("--head", default=None, help="local EAGLE-3 head folder (tests); default: download EAGLE_HEAD")
    parser.add_argument("--device-map", default="auto")
    args = parser.parse_args()
    started = perf_counter()
    sys.path.insert(0, str(args.eagle_src))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import torch
    from huggingface_hub import snapshot_download

    from eagle.model import ea_model as ea_module
    from eagle.model.ea_model import EaModel
    from eagle_memory import NgramMemory
    from memory_bank import load_bundle

    torch.backends.cuda.matmul.allow_tf32 = False
    with ZipFile(args.prompts) as z:
        manifest = json.loads(z.read("manifest.json"))
        reference = {}
        for name in z.namelist():
            if name.startswith("rows/"):
                row = json.loads(z.read(name))
                if "target_ar" in row.get("runs", {}):
                    reference[row["prompt"]] = row["runs"]["target_ar"]["tokens"]
    prompts = manifest["prompts"][:args.limit]
    revisions = manifest["models"]
    base = args.base or snapshot_download(TARGET, revision=revisions[TARGET],
                                          allow_patterns=["*.json", "*.safetensors", "tokenizer*"])
    head = args.head or snapshot_download(EAGLE_HEAD)
    def digest(path):
        h = sha256()
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(1 << 24), b""):
                h.update(block)
        return h.hexdigest()

    head_files = {p.name: digest(p) for p in sorted(Path(head).glob("*")) if p.is_file()}
    cuda = torch.cuda.is_available()
    sync = torch.cuda.synchronize if cuda else (lambda: None)
    model = EaModel.from_pretrained(base_model_path=base, ea_model_path=head, use_eagle3=True,
                                    torch_dtype=torch.float16 if cuda else torch.float32, low_cpu_mem_usage=True,
                                    device_map=args.device_map if cuda else None, total_token=60, depth=7, top_k=10,
                                    **(dict(max_memory={0: "13GiB", 1: "14GiB"}) if cuda and
                                       torch.cuda.device_count() > 1 else {}))
    model.eval()
    _, _, corpus_docs, bundle_sha = load_bundle(args.bundle)
    corpus = NgramMemory()
    for doc in corpus_docs:
        corpus.add(doc["output_tokens"])
    outputs = NgramMemory()
    probe = Probe(model, ea_module, sync, corpus, outputs)
    args.output.mkdir(parents=True, exist_ok=True)
    rows_path = args.output/"rows.jsonl"
    done = {}
    if rows_path.is_file():
        for line in rows_path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done[r["prompt"]] = r
                outputs.add(r["runs"]["eagle3_mem"]["tokens"])
    info = dict(revision=args.revision, eagle_commit=(args.eagle_src/"COMMIT").read_text().strip()
                if (args.eagle_src/"COMMIT").is_file() else None, head=EAGLE_HEAD, head_files=head_files,
                target=TARGET, target_revision=revisions.get(TARGET), suite=manifest.get("suite"),
                suite_revision=manifest.get("revision"), bundle_sha256=bundle_sha, max_new=args.max_new,
                settings=dict(total_token=60, depth=7, top_k=10, chain=CHAIN, min_key=2,
                              weights=dict(history=1., corpus=CORPUS_WEIGHT, outputs=OUTPUT_WEIGHT)),
                devices=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())] if cuda else ["cpu"],
                dtype="float16" if cuda else "float32", method=__doc__.strip())
    with torch.inference_mode():
        warm = prompts[0]["prompt_tokens"]
        for arm in ARMS:      # compile kernels and fill caches; not logged
            generate(model, probe, arm, warm, 16, sync, torch)
        with rows_path.open("a") as log:
            for i, prompt in enumerate(prompts):
                if prompt["id"] in done:
                    continue
                if (perf_counter() - started) / 3600 > args.hours:
                    print(f"Stopping at {i}/{len(prompts)}: time budget reached", flush=True)
                    break
                order = arm_order(i)
                runs = {arm: generate(model, probe, arm, prompt["prompt_tokens"], args.max_new, sync, torch)
                        for arm in order}
                outputs.add(runs["eagle3_mem"]["tokens"])
                row = dict(prompt=prompt["id"], dataset=prompt["dataset"], position=i, order=order, runs=runs)
                log.write(json.dumps(row) + "\n")
                log.flush()
                done[prompt["id"]] = row
                if (i + 1) % 10 == 0:
                    t = {a: sum(r["runs"][a]["wall_ms"] for r in done.values()) /
                         sum(r["runs"][a]["new_tokens"] for r in done.values()) for a in ARMS}
                    print(f"{i + 1}/{len(prompts)} ms/token " + " ".join(f"{a} {v:.2f}" for a, v in t.items()),
                          flush=True)
    rows = [done[p["id"]] for p in prompts if p["id"] in done]
    result = dict(info, finished=len(rows) == len(prompts), completed=len(rows), planned=len(prompts),
                  summary=summarize(rows, reference, args.max_new) if rows else None)
    (args.output/"eagle3_results.json").write_text(json.dumps(result, indent=1))
    with ZipFile(args.output/"eagle3_results.zip", "w") as z:
        z.write(args.output/"eagle3_results.json", "eagle3_results.json")
        z.write(rows_path, "rows.jsonl")
    print(json.dumps(result["summary"], indent=1) if result["summary"] else "no rows", flush=True)


if __name__ == "__main__":
    main()
