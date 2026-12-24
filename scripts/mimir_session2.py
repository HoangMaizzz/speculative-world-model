"""MimirDraft, Kaggle session 2: does the gain hold on code, on Llama and when the domain changes?

  code    test 1 on Qwen2.5-1.5B -> 7B, 100 HumanEval + 100 MBPP prompts: target alone and nine tree arms
  switch  test 3 on the same models: 50 math, 50 code, 50 math, 50 code prompts, math and code store both present, every
          draft runs to 16 tokens; fixed weights, MimirDraft frozen after 50 prompts, MimirDraft learning throughout.
          Prompts and order are those of order 1 of the CPU replay (experiments/recall_2026_12_24/run_all.py)
  llama   test 1 on Llama-3.2-1B -> 3.1-8B, the 200 math prompts

Decoding, checks, resume and files are those of mimir_session.py. One process per model pair (--models qwen, then llama):
memory of the first pair is gone before the second loads. --models access only checks that every model can be downloaded.
Predictions: docs/MEMORY_E2E_PREDICTIONS.vi.md, P111, P117-P125. Scoring: mimir_score2.py.
Exit code 3: paused at the time budget; run again with --resume."""

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter
from zipfile import ZipFile

from mimir_session import LIMIT, TARGET, pack, phase, restore

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = "mimir_session2.zip"
PHASES = {"qwen": ("code", "switch"), "llama": ("llama",)}
LOGS = {"math": "placement", "code": "tablecode", "llama": "llama_staged"}      # earlier sessions that hold the prompts
STORES = {"math": "qwen_math", "code": "qwen_code", "llama": "llama_math"}
BLOCK = 50
SWITCH_SEED = 1


def switch_order(groups):
    """Indices of order 1 of the replay: the first 50 prompts of each dataset, shuffled inside each domain, then math,
    code, math, code in blocks of 50. `groups`: dataset of every math prompt followed by every code prompt."""
    import numpy as np
    groups, pick = np.array(groups), {0: [], 1: []}
    for name in dict.fromkeys(groups.tolist()):
        ids = np.where(groups == name)[0]
        pick[int(ids[0] >= 200)] += ids[:BLOCK].tolist()
    rng = np.random.default_rng(SWITCH_SEED)
    math, code = (rng.permutation(pick[d]).tolist() for d in (0, 1))
    return math[:BLOCK] + code[:BLOCK] + math[BLOCK:] + code[BLOCK:]


def workload():
    """{phase: (prompts [(id, dataset, tokens)], documents)}, {pair: (models, eos)}, math outputs of the target, dev weights"""
    from round_value import corpora
    logs, stores = {}, {}
    for name, archive in LOGS.items():
        with ZipFile(ROOT/f"experiments/archive/full_eval_results_{archive}.zip") as z:
            logs[name] = json.loads(z.read("manifest.json"))
        seeds, texts = corpora(STORES[name])
        stores[name] = seeds + texts
        assert len(logs[name]["prompts"]) == 200 and len(stores[name]) == 3016
    assert logs["math"]["eos"] == logs["code"]["eos"] and logs["math"]["models"] == logs["code"]["models"]
    prompts = {name: [(p["id"], p["dataset"], p["prompt_tokens"]) for p in log["prompts"]] for name, log in logs.items()}
    both = prompts["math"] + prompts["code"]
    mixed = [both[i] for i in switch_order([d for _, d, _ in both])]
    with ZipFile(ROOT/"experiments/mimir_session1/mimir_session1.zip") as z:    # same models, GPUs and code path for the target
        rows = [json.loads(z.read(n)) for n in z.namelist() if n.startswith("speed/")]
    weights = json.loads((ROOT/"configs/mimir_dev_weights.json").read_text())["weights"]
    return (dict(code=(prompts["code"], stores["code"]), switch=(mixed, (stores["math"], stores["code"])), llama=(prompts["llama"], stores["llama"])),
            dict(qwen=(logs["code"]["models"], set(logs["code"]["eos"])), llama=(logs["llama"]["models"], set(logs["llama"]["eos"]))),
            {r["id"]: r["runs"][TARGET]["tokens"] for r in rows}, weights)


def experiment(out, pair, work, eos, math_targets, dev_weights, q, p, limit, left):
    from mimir_engine import SPEED, SWITCH, Engine

    def run(name, configs, **options):
        prompts, documents = work[name]
        return phase(out, name, prompts, configs, lambda cfg: Engine(cfg, eos, q.config.vocab_size, documents, dev_weights),
                     q, p, eos, limit, left, archive=ARCHIVE, **options)
    if pair == "llama":
        return run("llama", SPEED, fatal=True) is not None
    code = run("code", SPEED, fatal=True)
    if code is None:
        return False
    targets = math_targets | {r["id"]: r["runs"][TARGET]["tokens"] for r in code}
    return run("switch", SWITCH, targets=targets, base_arm="fixed64", fatal=False) is not None


def access(pairs):
    """Fail before any GPU work when a gated model cannot be downloaded."""
    from huggingface_hub import hf_hub_download
    for models, _ in pairs.values():
        for name, revision in models.items():
            try:
                hf_hub_download(name, "config.json", revision=revision)
            except Exception as error:      # the message of the library can hold request details: name the type only
                raise SystemExit(f"Cannot download {name} ({type(error).__name__}). For Llama: the account of HF_TOKEN must have "
                                 "accepted the licence of both Llama models, and the token must be allowed to read gated models.")
            print(f"Access checked: {name}", flush=True)


def main():
    started = perf_counter()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--models", choices=("access", *PHASES), required=True)
    parser.add_argument("--hours", type=float, default=11.)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    from dataclasses import asdict
    work, pairs, math_targets, weights = workload()
    if args.models == "access":
        return access(pairs)
    import torch
    import transformers
    from huggingface_hub import snapshot_download
    from threadpoolctl import threadpool_limits
    from benchmark_full_eval import RunState, make_infer
    from benchmark_online_corpus import atomic, canonical
    from suffix_lab.runtime import load_model, load_target
    import device_profile
    from frontier_e2e_core import Handoff
    from mimir_engine import SPEED, SWITCH, Engine, library, run
    from model_families import FAMILIES

    devices = device_profile.check(torch)
    library()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    if args.resume:
        restore(out, args.resume, [name for names in PHASES.values() for name in names])
    manifest = json.loads(canonical(dict(
        protocol="mimir-session2-v1", revision=args.revision, models={k: m for k, (m, _) in pairs.items()}, limit=LIMIT,
        prompts={name: [i for i, _, _ in w[0]] for name, w in work.items()}, switch_seed=SWITCH_SEED, block=BLOCK,
        arms=dict(code_and_llama={TARGET: None, **{a: asdict(c) for a, c in SPEED.items()}}, switch={a: asdict(c) for a, c in SWITCH.items()}),
        order="Williams", devices=devices, torch=str(torch.__version__), transformers=transformers.__version__,
        cuda=torch.version.cuda, dtype="float16")))
    path = out/"manifest.json"
    if path.is_file() and json.loads(path.read_bytes()) != manifest:
        raise ValueError("The resumed results come from different code, prompts or hardware")
    atomic(path, manifest)
    if all(len(list((out/name).glob("*.json"))) == len(work[name][0]) for name in PHASES[args.models]):
        print(f"{args.models}: already finished", flush=True)
        return
    models, eos = pairs[args.models]
    family = FAMILIES[args.models]
    assert set(models) == {family["drafter"], family["target"]}
    paths = {name: snapshot_download(name, revision=models[name], allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"])
             for name in models}
    q = load_model(paths[family["drafter"]], device_profile.drafter_device())
    p, _, _ = load_target(paths[family["target"]], dict(target_precision="fp16", target_gpu0_layers=family["eval_gpu0_layers"],
                                                        exclude_inter_gpu_transfer_time=False, single_device=device_profile.single()))
    with torch.inference_mode(), threadpool_limits(limits=2):
        for name in PHASES[args.models]:        # untimed warm-up of every arm, on memories that are thrown away
            prompts, documents = work[name]
            make_infer(q, p, eos, 24, RunState(), measure=False)(prompts[0][2], None, TARGET)
            small = tuple(d[:16] for d in documents) if name == "switch" else documents[:16]
            for cfg in (SWITCH if name == "switch" else SPEED).values():
                run(q, p, prompts[0][2], Engine(cfg, eos, q.config.vocab_size, small, weights), eos, 24, Handoff(mode=cfg.stop) if cfg.stop else None)
        print(f"{args.models}: ready after {(perf_counter()-started)/60:.1f} min", flush=True)
        finished = experiment(out, args.models, work, eos, math_targets, weights, q, p, LIMIT, lambda: args.hours*3600 - (perf_counter()-started))
    atomic(out/f"status_{args.models}.json", dict(finished=finished))
    pack(out, ARCHIVE)
    print(f"{args.models}: {'finished' if finished else 'paused'}", flush=True)
    if not finished:
        sys.exit(3)


if __name__ == "__main__":
    main()
