"""Collect long chain-of-thought traces for the suffix-reuse headroom test (Kaggle T4 x2, greedy, fp16).

Phase 1 (target): DeepSeek-R1-Distill-Qwen-7B generates greedily on 40 MATH-500 problems (levels 3-5), up to
--max-new tokens each, split 14/14 layers over the two T4s. Phase 2 (drafter): the target is unloaded and
DeepSeek-R1-Distill-Qwen-1.5B is teacher-forced on every finished trajectory; its argmax, top-1 log-probability,
the rank of the target token and its top-4 IDs are stored for every output position.

No speculative decoding runs here: the target's own greedy output is the reference that the CPU replay
(scripts/longcot_reuse_analysis.py) uses. Progress is saved after every prompt; exit code 3 means the time budget
ran out and the same command with --resume continues.
"""

import argparse
import gc
from hashlib import sha256
import json
import math
from pathlib import Path
from random import Random
import sys
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"scripts"))
sys.path.insert(0, str(ROOT/"src"))

TARGET = "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
DRAFTER = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
DATASET = "HuggingFaceH4/MATH-500"
LEVELS = {5: 14, 4: 13, 3: 13}
SMOKE_LEVELS = {5: 1, 3: 1}
SEED = "longcot-reuse-40-v1"
INSTRUCTION = "\nPlease reason step by step, and put your final answer within \\boxed{}."
GPU0_LAYERS = 14
ARCHIVE = "longcot_reuse_traces.zip"
FILES = ("manifest.json", "traces.jsonl", "drafter.jsonl")
PROBES = ("Solve: 12 + 23 =", "\\boxed{42}", "Wait, let me double-check that.", "\n\n**Step 3:** $x^2+1$")
PATTERNS = ["*.json", "*.safetensors", "*.txt", "*.model"]
RESERVE = 600  # seconds kept for the drafter pass


def plan_prompts(rows, levels=LEVELS, seed=SEED):
    """Deterministic stratified sample of MATH-500 indices, interleaved across levels (5, 4, 3, 5, ...)."""
    by_level = {}
    for i, row in enumerate(rows):
        by_level.setdefault(int(row["level"]), []).append(i)
    rng = Random(seed)
    picked = {}
    for level, count in sorted(levels.items(), reverse=True):
        pool = by_level.get(level, [])
        if len(pool) < count:
            raise ValueError(f"MATH-500 level {level} has only {len(pool)} problems")
        picked[level] = rng.sample(pool, count)
    order = []
    for j in range(max(levels.values())):
        for level in sorted(levels, reverse=True):
            if j < len(picked[level]):
                order.append(picked[level][j])
    return order


def read_jsonl(path):
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def append_jsonl(path, record):
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, separators=(",", ":")) + "\n")


def pack(out):
    temporary = out/(ARCHIVE + ".tmp")
    with ZipFile(temporary, "w", ZIP_DEFLATED) as z:
        for name in FILES:
            if (out/name).is_file():
                z.write(out/name, name)
    temporary.replace(out/ARCHIVE)


def restore(out, archive):
    """Unpack a previous archive into an empty output folder."""
    if (out/"manifest.json").exists():
        return
    with ZipFile(archive) as z:
        for name in FILES:
            if name in z.namelist():
                (out/name).write_bytes(z.read(name))


def identity(manifest):
    keys = ("protocol", "source_revision", "target", "drafter", "dataset", "max_new", "smoke",
            "prompts", "instruction", "gpu0_layers", "eos", "vocab_sha256")
    return {k: manifest[k] for k in keys}


def resolve(name, pinned):
    if pinned:
        return pinned
    from huggingface_hub import HfApi
    return HfApi().model_info(name).sha


def check_tokenizers(target_path, drafter_path):
    from transformers import AutoTokenizer
    a = AutoTokenizer.from_pretrained(target_path, local_files_only=True)
    b = AutoTokenizer.from_pretrained(drafter_path, local_files_only=True)
    va, vb = a.get_vocab(), b.get_vocab()
    if any(vb.get(token) != idx for token, idx in va.items()):
        raise AssertionError("Drafter and target token IDs differ")
    for text in PROBES:
        if a.encode(text) != b.encode(text):
            raise AssertionError(f"Tokenizer encoding differs on {text!r}")
    return a, sha256(json.dumps(va, sort_keys=True).encode()).hexdigest()


def eos_ids(tokenizer, path):
    from transformers import GenerationConfig
    ids = {tokenizer.eos_token_id}
    try:
        configured = GenerationConfig.from_pretrained(path, local_files_only=True).eos_token_id
        ids |= set(configured if isinstance(configured, list) else [configured])
    except OSError:
        pass
    return sorted(i for i in ids if i is not None)


def drafter_predictions(model, prompt, output, chunk=256):
    """Teacher-forced drafter argmax for every output position (row j predicts output[j] from its prefix)."""
    import torch

    with torch.inference_mode():
        sequence = list(prompt) + list(output)
        if not prompt or not output or min(sequence) < 0 or max(sequence) >= model.config.vocab_size:
            raise ValueError("Trajectory is empty or contains a token outside the drafter vocabulary")
        ids = torch.tensor([sequence[:-1]], device=model.device)
        hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state[0, len(prompt) - 1:]
        truth = torch.tensor(output, device=model.device)
        top1, logp, rank, top4 = [], [], [], []
        for s in range(0, hidden.shape[0], chunk):
            logits = model.lm_head(hidden[s:s + chunk]).float()
            if not torch.isfinite(logits).all():
                raise FloatingPointError("Non-finite drafter logits")
            winner = logits.argmax(-1)
            lp = logits.log_softmax(-1)
            true = truth[s:s + chunk]
            true_logit = logits.gather(1, true[:, None])
            top1 += winner.tolist()
            logp += lp.gather(1, winner[:, None]).squeeze(1).tolist()
            rank += (logits > true_logit).sum(-1).tolist()
            top4 += logits.topk(4).indices.tolist()
    if len(top1) != len(output):
        raise RuntimeError("Drafter rows do not match the trajectory length")
    return dict(q_top1=top1, q_logp=[round(v, 4) for v in logp], q_true_rank=rank, q_top4=top4)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--revision", required=True, help="source commit SHA recorded in the manifest")
    parser.add_argument("--max-new", type=int, default=4096)
    parser.add_argument("--hours", type=float, default=9.0)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--smoke", action="store_true", help="2 prompts, 256 tokens")
    parser.add_argument("--target-revision")
    parser.add_argument("--drafter-revision")
    args = parser.parse_args()
    if not 1 <= args.max_new <= 4096:
        parser.error("--max-new must be between 1 and 4096")
    if not math.isfinite(args.hours) or args.hours <= 0:
        parser.error("--hours must be positive and finite")
    started = perf_counter()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    if args.resume:
        restore(out, args.resume)

    import torch
    from datasets import load_dataset
    from huggingface_hub import snapshot_download
    from benchmark_dllm_ar32 import decode_ar
    from suffix_lab.runtime import load_model, load_target

    if torch.cuda.device_count() != 2 or any("T4" not in torch.cuda.get_device_name(i) for i in (0, 1)):
        raise RuntimeError("Select GPU T4 x2")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    lock = json.loads((ROOT/"source-lock.json").read_text())
    max_new = 256 if args.smoke else args.max_new
    levels = SMOKE_LEVELS if args.smoke else LEVELS
    old = json.loads((out/"manifest.json").read_text()) if (out/"manifest.json").is_file() else None
    target_rev = resolve(TARGET, args.target_revision or (old and old["target"]["revision"]))
    drafter_rev = resolve(DRAFTER, args.drafter_revision or (old and old["drafter"]["revision"]))
    paths = {name: snapshot_download(name, revision=rev, allow_patterns=PATTERNS)
             for name, rev in ((TARGET, target_rev), (DRAFTER, drafter_rev))}
    tokenizer, vocab_hash = check_tokenizers(paths[TARGET], paths[DRAFTER])
    eos = eos_ids(tokenizer, paths[TARGET])
    data = load_dataset(DATASET, split="test", revision=lock["datasets"][DATASET])
    prompts = []
    for i in plan_prompts(data, levels):
        row = data[i]
        tokens = tokenizer.apply_chat_template([{"role": "user", "content": row["problem"] + INSTRUCTION}],
                                               tokenize=True, add_generation_prompt=True)
        prompts.append(dict(id=f"math500:{i}", level=int(row["level"]), subject=row["subject"],
                            prompt_tokens=list(tokens)))
    manifest = dict(protocol="longcot-reuse-v1", source_revision=args.revision,
                    target=dict(name=TARGET, revision=target_rev), drafter=dict(name=DRAFTER, revision=drafter_rev),
                    dataset=dict(name=DATASET, revision=lock["datasets"][DATASET]), max_new=max_new,
                    instruction=INSTRUCTION, gpu0_layers=GPU0_LAYERS, eos=eos, vocab_sha256=vocab_hash,
                    torch=torch.__version__, gpus=[torch.cuda.get_device_name(i) for i in (0, 1)], smoke=args.smoke,
                    prompts=[dict(id=p["id"], level=p["level"], subject=p["subject"],
                                  prompt_sha256=sha256(json.dumps(p["prompt_tokens"]).encode()).hexdigest())
                             for p in prompts], finished=False)
    if old is not None and identity(old) != identity(manifest):
        raise ValueError("The output folder holds a different configuration; use a new --output")
    (out/"manifest.json").write_text(json.dumps(manifest, indent=1))
    pack(out)
    traces = {r["id"]: r for r in read_jsonl(out/"traces.jsonl")}
    budget = args.hours * 3600

    todo = [p for p in prompts if p["id"] not in traces]
    paused = False
    if todo:
        model, _, _ = load_target(paths[TARGET], dict(target_precision="fp16", target_gpu0_layers=GPU0_LAYERS,
                                                      exclude_inter_gpu_transfer_time=False))
        spent = []
        for p in todo:
            elapsed = perf_counter() - started
            # Keep RESERVE seconds for the drafter pass so a paused run can still be analysed.
            if spent and elapsed + 1.2 * max(spent) + RESERVE > budget:
                paused = True
                print(f"Time budget reached after {len(traces)} prompts; running the drafter pass, then pausing.",
                      flush=True)
                break
            t0 = perf_counter()
            with torch.inference_mode():
                result = decode_ar(model, p["prompt_tokens"], set(eos), max_new, check_finite=True)
            seconds = perf_counter() - t0
            tokens = result["token_ids"]
            record = dict(id=p["id"], level=p["level"], subject=p["subject"], prompt_tokens=p["prompt_tokens"],
                          output_tokens=tokens, hit_eos=bool(tokens) and tokens[-1] in eos,
                          seconds=round(seconds, 2), tokens_per_second=round(len(tokens) / seconds, 3))
            append_jsonl(out/"traces.jsonl", record)
            traces[p["id"]] = record
            pack(out)
            done = len(traces)
            spent.append(seconds)
            print(f"[{done}/{len(prompts)}] {p['id']} level {p['level']}: {len(tokens)} tokens, "
                  f"{record['tokens_per_second']} tok/s, eos={record['hit_eos']}", flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()

    predicted = {r["id"]: r for r in read_jsonl(out/"drafter.jsonl")}
    pending = [traces[p["id"]] for p in prompts if p["id"] in traces and p["id"] not in predicted]
    if pending:
        def load_fp32_drafter():
            from transformers import AutoModelForCausalLM
            return AutoModelForCausalLM.from_pretrained(paths[DRAFTER], local_files_only=True,
                                                       torch_dtype=torch.float32, device_map={"": "cuda:0"}).eval()

        precision = "fp32" if any(r.get("precision") == "fp32" for r in predicted.values()) else "fp16"
        drafter = load_fp32_drafter() if precision == "fp32" else load_model(paths[DRAFTER], "cuda:0")
        for record in pending:
            try:
                preds = drafter_predictions(drafter, record["prompt_tokens"], record["output_tokens"])
            except FloatingPointError:
                if precision != "fp16":
                    raise
                # Keep the trace usable: redo this and later prompts in FP32 and record the precision.
                print("Non-finite FP16 drafter logits: reloading the drafter in FP32", flush=True)
                del drafter
                gc.collect()
                torch.cuda.empty_cache()
                drafter = load_fp32_drafter()
                precision = "fp32"
                preds = drafter_predictions(drafter, record["prompt_tokens"], record["output_tokens"])
            result = dict(id=record["id"], precision=precision, **preds)
            append_jsonl(out/"drafter.jsonl", result)
            predicted[record["id"]] = result
            pack(out)
            agree = sum(a == b for a, b in zip(preds["q_top1"], record["output_tokens"])) / len(preds["q_top1"])
            print(f"drafter {record['id']}: top-1 agreement {agree:.3f}", flush=True)
        del drafter
        gc.collect()
        torch.cuda.empty_cache()
    manifest["finished"] = all(p["id"] in traces and p["id"] in predicted for p in prompts)
    (out/"manifest.json").write_text(json.dumps(manifest, indent=1))
    pack(out)
    print(out/ARCHIVE, flush=True)
    if paused:
        print("Paused: rerun with --resume pointing at the archive above to finish the remaining prompts.",
              flush=True)
        raise SystemExit(3)


if __name__ == "__main__":
    main()
