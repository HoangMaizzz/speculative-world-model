"""Recompute every first divergence from the target in FP32 (W2 of the 17/12 mock review).

For each unique case (prompt + target prefix up to the first differing position, the target's token and the arm's
token) run the target P once in FP32 on the matched prefix and record the logit gap between the two candidate tokens,
P's FP32 argmax and its top-1 minus top-2 margin. Cases come from experiments/divergence/cases.json (built from the
logged rows of nine suites). Output: one JSON line per case.

FP32 weights do not fit two T4s whole, so layers that do not fit are offloaded to CPU (accelerate device_map). GPU 0
keeps headroom for the offloaded lm_head (2 GiB in FP32), which accelerate moves onto it at every forward, and only the
last position's logits are computed (19/12: the Spec-Bench cases, up to 1,552 tokens, ran out of memory on GPU 0)."""
import argparse
import inspect
import json
import os
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
from transformers import AutoModelForCausalLM

MODELS = {"qwen": ("Qwen/Qwen2.5-7B-Instruct", "a09a35458c702b33eeacc393d103063234e8bc28"),
          "llama": ("meta-llama/Llama-3.1-8B-Instruct", "0e9e39f249a16976918f6564b8830bc894c89659")}


def load(family, dtype=torch.float32, max_memory=None):
    name, revision = MODELS[family]
    kwargs = dict(torch_dtype=dtype, revision=revision, low_cpu_mem_usage=True)
    if torch.cuda.is_available():
        kwargs.update(device_map="auto", max_memory=max_memory or {0: "10GiB", 1: "13GiB", "cpu": "40GiB"})
    return AutoModelForCausalLM.from_pretrained(name, **kwargs).eval()


@torch.no_grad()
def score(model, case):
    ids = torch.tensor([case["prompt_tokens"] + case["prefix"]])
    device = next(model.parameters()).device
    extra = {"logits_to_keep": 1} if "logits_to_keep" in inspect.signature(model.forward).parameters else {}
    logits = model(ids.to(device), **extra).logits[0, -1].float()
    top = torch.topk(logits, 2)
    a, b = case["target_token"], case["arm_token"]
    return dict(prompt=case["prompt"], family=case["family"], k=case["k"], target_token=a, arm_token=b,
                fp16_margin=case.get("fp16_margin"), seen_in=case.get("seen_in"),
                fp32_gap_target_minus_arm=float(logits[a] - logits[b]), fp32_argmax=int(top.indices[0]),
                fp32_top1_minus_top2=float(top.values[0] - top.values[1]),
                fp32_argmax_is=("target" if int(top.indices[0]) == a else "arm" if int(top.indices[0]) == b else "other"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=Path, default=Path(__file__).resolve().parents[1]/"experiments/divergence/cases.json")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--families", default="qwen,llama")
    args = parser.parse_args()
    cases = json.loads(args.cases.read_text())
    done = set()
    if args.out.exists():
        done = {(r["family"], r["prompt"], r["k"], r["target_token"], r["arm_token"]) for r in map(json.loads, args.out.open())}
    for family in args.families.split(","):
        todo = [c for c in cases if c["family"] == family
                and (c["family"], c["prompt"], c["k"], c["target_token"], c["arm_token"]) not in done]
        if not todo:
            continue
        model = load(family)
        for i, case in enumerate(todo, 1):
            row = score(model, case)
            with args.out.open("a") as fp:
                fp.write(json.dumps(row) + "\n")
            print(f"{family} {i}/{len(todo)} {case['prompt']} k={case['k']} gap={row['fp32_gap_target_minus_arm']:+.4f} "
                  f"argmax={row['fp32_argmax_is']}", flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
