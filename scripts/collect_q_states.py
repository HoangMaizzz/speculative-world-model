"""Log the drafter's final hidden states for the state-keyed memory replay.

Runs one frontier arm (fuse_only by default: same W32 + Soft Backoff drafting as the baseline, no
separate KV fill) with an online corpus, and stores for every
round the draft, the committed tokens and one fp16 hidden-state row per draft token. The output
ZIP feeds scripts/q_state_knn_replay.py, which runs on CPU."""

import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import numpy as np

from benchmark_online_corpus import DATA_SHA256, atomic, canonical, load_data

ARCHIVE = "q_states_results.zip"


def row_record(prompt, result):
    rounds = [dict(offset=r["offset"], draft=list(r["draft"]), emitted=list(r["emitted"]),
                   accepted=r["accepted"], main_accepted=r["main_accepted"], q_packets=r["q_packets"])
              for r in result["rounds"]]
    return dict(id=prompt["id"], dataset=prompt["dataset"], prompt_tokens=prompt["prompt_tokens"],
                tokens=result["tokens"], rounds=rounds, counts=result["counts"])


def collect(q, p, prompts, corpus, eos, max_new, arm, out, run):
    """Sequential collection with a contiguous-prefix checkpoint in out/rows and out/states."""
    (out/"rows").mkdir(parents=True, exist_ok=True)
    (out/"states").mkdir(parents=True, exist_ok=True)
    for i, prompt in enumerate(prompts):
        row_path, state_path = out/"rows"/f"{i:03d}.json", out/"states"/f"{i:03d}.npy"
        if row_path.exists() and state_path.exists():
            row = json.loads(row_path.read_bytes())
            if row["id"] != prompt["id"]:
                raise ValueError(f"Checkpoint {row_path} belongs to another prompt")
            corpus.append([], row["tokens"])
            continue
        log = []
        start = perf_counter()
        result = run(q, p, prompt["prompt_tokens"], corpus, eos, max_new, arm, state_log=log)
        states = np.concatenate([t.numpy() for t in log]).astype(np.float16)
        if states.shape[0] != sum(len(r["draft"]) for r in result["rounds"]):
            raise RuntimeError("Hidden rows do not line up with draft tokens")
        np.save(state_path, states)
        atomic(row_path, row_record(prompt, result))
        corpus.append([], result["tokens"])
        print(f"{i+1}/{len(prompts)} {prompt['id']} rounds={len(result['rounds'])} "
              f"rows={states.shape[0]} {perf_counter()-start:.1f}s", flush=True)
    return len(prompts)


def archive(out, manifest, count):
    path = out/(ARCHIVE + ".tmp")
    with ZipFile(path, "w") as zf:
        zf.writestr("manifest.json", canonical(manifest), compress_type=ZIP_DEFLATED)
        for i in range(count):
            zf.write(out/"rows"/f"{i:03d}.json", f"rows/{i:03d}.json", compress_type=ZIP_DEFLATED)
            zf.write(out/"states"/f"{i:03d}.npy", f"states/{i:03d}.npy", compress_type=ZIP_STORED)
    path.replace(out/ARCHIVE)
    return out/ARCHIVE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--per-domain", type=int, default=50, choices=range(1, 51))
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--max-new", type=int, default=256, choices=range(1, 257))
    parser.add_argument("--arm", default="fuse_only")
    args = parser.parse_args()
    data = load_data(args.input)

    import torch
    from huggingface_hub import snapshot_download
    from threadpoolctl import threadpool_limits
    from benchmark_retrieval_ouro import plan
    from benchmark_retrieval_tree_100 import seed_index
    from frontier_e2e_core import ARMS, BASE, Index, run
    from suffix_lab.assets import AR, ROOT, TARGET
    from suffix_lab.runtime import load_model, load_target, tokenizers

    if args.arm not in ARMS or args.arm == BASE:
        parser.error("Pick a frontier arm other than the baseline path")
    if torch.cuda.device_count() != 2 or any("T4" not in torch.cuda.get_device_name(i) for i in (0, 1)):
        raise RuntimeError("Select GPU T4 x2")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    lock = json.loads((ROOT/"source-lock.json").read_text())
    paths = {name: snapshot_download(name, revision=lock["models"][name],
                                    allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"])
             for name in (AR, TARGET)}
    tokenizer, identity = tokenizers(paths)
    excluded = {record["id"] for record in data["corpus"] + data["prompts"]}
    prompts = plan(tokenizer, lock["datasets"], args.per_domain, excluded, offset=args.offset)
    if Counter(r["dataset"] for r in prompts) != {"math500": args.per_domain, "gsm8k": args.per_domain}:
        raise RuntimeError("Invalid prompt plan")
    q = load_model(paths[AR], "cuda:1")
    p, _, _ = load_target(paths[TARGET], dict(target_precision="fp16", target_gpu0_layers=18,
                                              exclude_inter_gpu_transfer_time=False))
    eos = set(data["eos"])
    manifest = json.loads(canonical(dict(
        revision=args.revision, arm=args.arm, settings=asdict(ARMS[args.arm]), prompts=prompts,
        per_domain=args.per_domain, per_domain_offset=args.offset, max_new=args.max_new,
        corpus_sha256=DATA_SHA256, eos=sorted(eos),
        seed_documents=16, hidden_size=q.config.hidden_size, state="final hidden state after the last norm, "
        "one fp16 row per draft token, in draft order", models={n: lock["models"][n] for n in paths},
        datasets=lock["datasets"], vocab_sha256=identity["shared_vocab_sha256"], torch=str(torch.__version__))))
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    path = out/"manifest.json"
    if path.exists() and json.loads(path.read_bytes()) != manifest:
        raise ValueError("Output directory already holds a different collection")
    atomic(path, manifest)
    with torch.inference_mode(), threadpool_limits(limits=2):
        count = collect(q, p, prompts, seed_index(Index, data), eos, args.max_new, args.arm, out, run)
    print(archive(out, manifest, count), flush=True)


if __name__ == "__main__":
    main()
