"""Tree-packed vs sequential logits of the drafter on the same prefixes (review round 2, P41).

The method claims that memory changes only how many Q calls produce Q's greedy chain, never the chain. That is exact
in exact arithmetic; in FP16 a tree-packed forward (many rows, a custom mask) and one-token-at-a-time decoding can
round differently, and at a near tie the greedy token can flip. This audit measures how often that happens.

For each of the first 50 + 50 Main prompts: Q decodes 48 tokens greedily one token per call (the reference, logits
kept), then the same 48 positions are recomputed in three packets of 16, the way the drafter does: the committed
prefix in the KV cache, one root row plus the 15 chain tokens, and next to each chain token a sibling leaf holding
Q's runner-up token there (so the packet has 31 rows and a tree mask). A second pass recomputes the same positions
as a plain causal chunk (no siblings). Every position records whether the argmax agrees with the sequential one, the
largest absolute logit difference, and the sequential top-1 minus top-2 log-probability margin. Both are done for
the FP16 drafter and for an FP32 copy of it.
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
STEPS, BLOCK, PER_DOMAIN = 48, 16, 50


def sequential(model, prompt, steps):
    """Greedy decode, one token per call; returns the tokens and the float32 logits of every step."""
    import torch

    from retrieval_alignment_core import ids_tensor
    cache = model.model(ids_tensor(model, prompt[:-1]), use_cache=True).past_key_values
    token, tokens, rows = prompt[-1], [], []
    for _ in range(steps):
        logits = model(ids_tensor(model, [token]), past_key_values=cache, use_cache=True).logits[0, -1].float()
        rows.append(logits)
        token = int(logits.argmax())
        tokens.append(token)
    return tokens, torch.stack(rows)


def packed_logits(model, prompt, tokens, reference, tree):
    """Logits of the 48 positions recomputed in packets of BLOCK rows (+ runner-up siblings when `tree`)."""
    import torch

    from frontier_e2e_core import packed
    from retrieval_alignment_core import ids_tensor
    full = list(prompt) + list(tokens)
    cache = model.model(ids_tensor(model, prompt[:-1]), use_cache=True).past_key_values
    out = []
    for b in range(0, len(tokens), BLOCK):
        base = cache.get_seq_length()                 # = len(prompt) - 1 + b
        root = full[base]
        chain = tokens[b:b + BLOCK - 1]
        rows = [root] + chain
        ancestors = [list(range(i + 1)) for i in range(len(rows))]
        positions = list(range(base, base + len(rows)))
        if tree:
            runner = reference[b:b + len(chain)].topk(2, dim=-1).indices[:, 1].tolist()
            for k, token in enumerate(runner, start=1):   # sibling of chain row k, same position
                rows.append(int(token))
                ancestors.append(list(range(k)) + [len(rows) - 1])
                positions.append(base + k)
        logits = packed(model, cache, base, tuple(rows), positions, ancestors, linear=not tree)
        out.append(logits[:len(chain) + 1].float())
        cache.crop(base)
        model.model(ids_tensor(model, [root] + chain), past_key_values=cache, use_cache=True)
    return torch.cat(out)[:len(tokens)]


def compare(reference, other):
    logp = reference.log_softmax(-1)
    top = logp.topk(2, dim=-1).values
    return dict(agree=(reference.argmax(-1) == other.argmax(-1)).tolist(),
                max_abs=(reference - other).abs().amax(-1).tolist(),
                margin=(top[:, 0] - top[:, 1]).tolist())


def summarize(records):
    agree = [a for r in records for a in r["agree"]]
    flips = [(m, d) for r in records for a, m, d in zip(r["agree"], r["margin"], r["max_abs"]) if not a]
    diffs = sorted(d for r in records for d in r["max_abs"])
    margins = sorted(m for r in records for m in r["margin"])
    quantile = lambda xs, q: xs[min(len(xs) - 1, int(q * len(xs)))] if xs else None  # noqa: E731
    return dict(positions=len(agree), argmax_flips=len(flips), flip_rate=len(flips) / max(1, len(agree)),
                prompts_with_flip=sum(not all(r["agree"]) for r in records),
                flip_margins=sorted(round(m, 5) for m, _ in flips),
                max_abs_logit_diff=dict(median=quantile(diffs, .5), p99=quantile(diffs, .99), max=diffs[-1]),
                positions_with_margin_below=dict(Counter({t: sum(m < t for m in margins) for t in (.01, .05, .1)})))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--revision", required=True)
    args = parser.parse_args()
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM

    from benchmark_full_eval import CONFIG, plan
    from benchmark_online_corpus import atomic, load_data
    from suffix_lab.runtime import tokenizers

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    data = load_data(args.input)
    lock = json.loads((ROOT/"source-lock.json").read_text())
    name, target = "Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-7B-Instruct"
    paths = {n: snapshot_download(n, revision=lock["models"][n],
                                  allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"]) for n in (name, target)}
    tokenizer, _ = tokenizers(paths, target)
    excluded = {r["id"] for r in data["corpus"] + data["prompts"]} | set(data.get("excluded_ids", ()))
    prompts = plan(tokenizer, lock["datasets"], excluded, CONFIG, per_domain=PER_DOMAIN)
    models = {"fp16": AutoModelForCausalLM.from_pretrained(paths[name], local_files_only=True, torch_dtype=torch.float16,
                                                          device_map={"": "cuda:1"}, attn_implementation="sdpa").eval(),
              "fp32": AutoModelForCausalLM.from_pretrained(paths[name], local_files_only=True, torch_dtype=torch.float32,
                                                          device_map={"": "cuda:0"}, attn_implementation="sdpa").eval()}
    args.output.mkdir(parents=True, exist_ok=True)
    result = dict(revision=args.revision, model=name, model_revision=lock["models"][name], steps=STEPS, block=BLOCK,
                  prompts=[p["id"] for p in prompts], method=__doc__.strip(), finished=False, precisions={})
    start = perf_counter()
    with torch.inference_mode():
        for precision, model in models.items():
            tree_records, chunk_records = [], []
            for i, prompt in enumerate(prompts):
                ids = list(prompt["prompt_tokens"])
                tokens, reference = sequential(model, ids, STEPS)
                tree_records.append(dict(prompt=prompt["id"], **compare(reference, packed_logits(
                    model, ids, tokens, reference, tree=True))))
                chunk_records.append(dict(prompt=prompt["id"], **compare(reference, packed_logits(
                    model, ids, tokens, reference, tree=False))))
                if (i + 1) % 20 == 0:
                    print(f"{precision} {i + 1}/{len(prompts)} {perf_counter() - start:.0f}s", flush=True)
            result["precisions"][precision] = dict(
                tree=summarize(tree_records), chunk=summarize(chunk_records),
                records=dict(tree=[dict(r, max_abs=[round(x, 5) for x in r["max_abs"]],
                                        margin=[round(x, 5) for x in r["margin"]]) for r in tree_records]))
            print(precision, json.dumps({k: v for k, v in result["precisions"][precision]["tree"].items()
                                         if k != "flip_margins"}), flush=True)
    result["finished"] = True
    result["seconds"] = round(perf_counter() - start, 1)
    atomic(args.output/"audit_results.json", result)
    print(args.output/"audit_results.json", flush=True)


if __name__ == "__main__":
    sys.exit(main())
