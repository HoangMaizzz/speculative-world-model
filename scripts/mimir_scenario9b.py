"""MimirDraft, Kaggle session 13: what session 12 left open in scenario 9.

Models, 300 holdout prompts, W = 64, store, precision and output limit of session 12; nine arms per prompt in a Williams order:
  target_ar, suffix_decoding+mem_all   the anchors that tie this session to the earlier ones
  nomem_own        same drafter, no memory, cost rule with constants measured on this arm itself. Session 12 gave it the constants of the
                   guide: one drafter call was worth 2.07 tokens there, a call without memory yields 1, so it always stopped after one token.
  select64         MimirDraft as in session 12, constants from 20 prompts
  select64_cal80   the same, constants from 80 prompts (the 20 and 60 more)
  select64_dedup   the same as select64, store without the 7 texts whose question resembles a holdout question (OVERLAP)
  tuned64_cost, mimir64_cost, mimirx64_cost   the cost rule of sessions 1-8 (own calls, running costs): the price of the reference rule
                   within one session, and the comparisons planned for session 11 (P165-P168)

OVERLAP: Jaccard above 0.2 between the 8-grams of tokens of the two prompts, chat template left out
(experiments/cpu_2026_12_22/near_duplicates.csv, `holdout_mixed`).

Checks, resume and files are those of mimir_session.py. Predictions: docs/MEMORY_E2E_PREDICTIONS.vi.md, P165-P168 and P190-P197.
Scoring: mimir_score9b.py. Exit code 3: paused at the time budget; run again with --resume."""

import argparse
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path
import sys
from time import perf_counter
from zipfile import ZipFile

from mimir_engine import OLD_RULE, SCENARIO9, Config
from mimir_scenario9 import SUFFIX, Published
from mimir_session import LIMIT, TARGET, pack, phase, restore

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE, PHASE = "mimir_session13.zip", "scenario9b"
OVERLAP = ("humaneval:33", "math_train:algebra:1394", "mbpp_train:616", "mbpp_train:643", "mbpp_train:743", "mbpp_train:777", "mbpp_validation:551")
CALIBRATION, SKIP = (20, 80), 4         # prompts outside the holdout behind the constants of select64 and select64_cal80; the first ones are left out


@dataclass(frozen=True)
class Arm(Config):
    costs: str = ""             # which constants: "guide20", "guide80", "nomem"; "": running costs
    drop: bool = False          # store without OVERLAP


def arm(cfg, **more):
    return Arm(**asdict(cfg), **more)


ARMS = {"nomem_own": arm(SCENARIO9["nomem"], costs="nomem"), "select64": arm(SCENARIO9["select64"], costs="guide20"),
        "select64_cal80": arm(SCENARIO9["select64"], costs="guide80"), "select64_dedup": arm(SCENARIO9["select64"], costs="guide20", drop=True),
        **{a: arm(OLD_RULE[a]) for a in ("tuned64_cost", "mimir64_cost", "mimirx64_cost")}}


def overlapping(documents):
    """positions in the holdout store of the texts in OVERLAP"""
    found = {}
    for archive in ("memory_corpus.zip", "memory_corpus_code.zip"):
        with ZipFile(ROOT/"experiments/archive"/archive) as z:
            for d in map(json.loads, z.open("outputs.jsonl")):
                if d["id"] in OVERLAP:
                    found[d["id"]] = tuple(d["output_tokens"])
    at = {name: [i for i, d in enumerate(documents) if tuple(d) == found[name]] for name in OVERLAP}
    assert all(len(v) == 1 for v in at.values()), at
    return {v[0] for v in at.values()}


def workload():
    """holdout prompts, 80 prompts outside it (20 per dataset; the first 20 are those of session 12), store texts, the 7 positions, EOS ids, models"""
    import mimir_scenario9
    import mimir_session2
    prompts, first, documents, eos, models = mimir_scenario9.workload()
    few, many = CALIBRATION
    assert len(first) == few
    outside, known = list(first), {i for i, _, _ in first}
    taken = dict.fromkeys((d for _, d, _ in first), few // 4)
    for i, d, t in mimir_session2.workload()[0]["switch"][0]:
        if i not in known and taken[d] < many // 4:
            taken[d] += 1
            outside.append((i, d, t))
    assert len({i for i, _, _ in outside}) == many and not {i for i, _, _ in outside} & {i for i, _, _ in prompts}
    return prompts, outside, documents, overlapping(documents), eos, models


def constants(rows):
    total = {k: sum(r[k] for r in rows) for k in rows[0] if k != "id"}
    return dict(q_ms=total["draft_ms"] / total["draft_forwards"], rate=total["tokens"] / (total["draft_ms"] + total["verify_ms"]), prompts=len(rows))


def calibrate(out, prompts, documents, eos, q, p, limit, sizes=CALIBRATION, skip=SKIP):
    """Frozen constants, once per session: the guide on every prompt outside the holdout, the drafter without memory on the first ones.
    Both decode with the running cost rule of the earlier sessions, from the state of its first round."""
    from benchmark_online_corpus import atomic
    from frontier_e2e_core import Handoff
    from mimir_engine import run
    from mimir_selection import make
    path = out/"costs.json"
    if path.is_file():
        return json.loads(path.read_bytes())
    log = {}
    for name, cfg, n in (("guide", SCENARIO9["tuned64_fc"], sizes[1]), ("nomem", SCENARIO9["nomem"], sizes[0])):
        engine, state, log[name] = make(replace(cfg, stop="cost"), eos, q.config.vocab_size, documents), Handoff(mode="cost"), []
        for pid, _, prompt in prompts[:n]:
            r = run(q, p, prompt, engine, eos, limit, state)
            log[name].append(dict(id=pid, tokens=len(r["tokens"]), **{k: r["counts"][k] for k in ("draft_forwards", "rounds", "draft_ms", "verify_ms")}))
    costs = dict(guide20=constants(log["guide"][skip:sizes[0]]), guide80=constants(log["guide"][skip:]), nomem=constants(log["nomem"][skip:]), log=log)
    atomic(path, costs)
    for name in ("guide20", "guide80", "nomem"):
        c = costs[name]
        print(f"Frozen costs, {name}: {c['q_ms']:.2f} ms per drafter call, {1000*c['rate']:.2f} tokens per second of rounds, one call is worth {c['q_ms']*c['rate']:.2f} tokens", flush=True)
    return json.loads(path.read_bytes())


def build(cfg, eos, vocab, documents, overlap):
    from mimir_selection import make
    return make(cfg, eos, vocab, [d for i, d in enumerate(documents) if i not in overlap] if cfg.drop else documents)


def stop_rule(cfg, costs):
    from frontier_e2e_core import Handoff
    from mimir_selection import rule
    return rule(cfg, costs[cfg.costs]["q_ms"], costs[cfg.costs]["rate"]) if cfg.costs else Handoff(mode=cfg.stop)


def experiment(out, prompts, documents, overlap, eos, q, p, limit, left, suffix_build, costs):
    return phase(out, PHASE, prompts, ARMS, lambda cfg: build(cfg, eos, q.config.vocab_size, documents, overlap), q, p, eos, limit, left, archive=ARCHIVE,
                 fatal=True, public=Published(documents, p, eos, limit, suffix_build, noisy=False), rule=lambda cfg: stop_rule(cfg, costs)) is not None


def main():
    started = perf_counter()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--hours", type=float, default=11.)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    import tempfile
    import torch
    import transformers
    from huggingface_hub import snapshot_download
    from threadpoolctl import threadpool_limits
    from benchmark_full_eval import make_infer
    from benchmark_online_corpus import atomic, canonical
    from suffix_lab.runtime import load_model, load_target
    import device_profile
    from machine_info import machine
    from mimir_engine import library, run
    import mimir_selection
    from model_families import FAMILIES

    suffix_build = Path(tempfile.gettempdir())/"mimir_suffix_build"
    devices = device_profile.check(torch)
    library()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    prompts, outside, documents, overlap, eos, models = workload()
    family, out = FAMILIES["qwen"], args.output
    out.mkdir(parents=True, exist_ok=True)
    if args.resume:
        restore(out, args.resume, (PHASE, "costs.json"))
    paths = {name: snapshot_download(name, revision=models[name], allow_patterns=["*.json", "*.safetensors", "*.txt"]) for name in (family["drafter"], family["target"])}
    q = load_model(paths[family["drafter"]], device_profile.drafter_device())
    p, _, _ = load_target(paths[family["target"]], dict(target_precision="fp16", target_gpu0_layers=family["eval_gpu0_layers"],
                                                        exclude_inter_gpu_transfer_time=False, single_device=device_profile.single()))
    manifest = json.loads(canonical(dict(
        protocol="mimir-scenario9b-v1", session=13, setting=PHASE, revision=args.revision, models=models, limit=LIMIT, prompts=[i for i, _, _ in prompts],
        calibration=[i for i, _, _ in outside], overlap=OVERLAP, arms={TARGET: None, SUFFIX: None, **{a: asdict(c) for a, c in ARMS.items()}},
        policies=mimir_selection.KINDS, guide="tuned", draw_seed=1, order="Williams", attention=[q.config._attn_implementation, p.config._attn_implementation],
        devices=devices, torch=str(torch.__version__), transformers=transformers.__version__, cuda=torch.version.cuda, dtype="float16")))
    path = out/"manifest.json"
    if path.is_file():
        old = json.loads(path.read_bytes())
        if {k: v for k, v in old.items() if k not in ("machine", "costs")} != manifest:
            raise ValueError("The resumed results come from different code, prompts or hardware")
    with torch.inference_mode(), threadpool_limits(limits=2):
        prompt = outside[0][2]          # untimed warm-up of every arm, on memories that are thrown away
        warm = Published(documents[:16], p, eos, 24, suffix_build, noisy=False)
        infer = make_infer(q, p, eos, 24, warm.state, measure=False)
        for name in (TARGET, SUFFIX):
            infer(prompt, None, name)
        guess = dict.fromkeys(("guide20", "guide80", "nomem"), dict(q_ms=45., rate=.02))
        for cfg in ARMS.values():
            run(q, p, prompt, build(cfg, eos, q.config.vocab_size, documents[:16], ()), eos, 24, stop_rule(cfg, guess))
        costs = calibrate(out, outside, documents, eos, q, p, LIMIT)
        atomic(path, manifest | dict(costs={k: v for k, v in costs.items() if k != "log"}, machine=machine()))
        print(f"Ready after {(perf_counter()-started)/60:.1f} min", flush=True)
        finished = experiment(out, prompts, documents, overlap, eos, q, p, LIMIT, lambda: args.hours*3600 - (perf_counter()-started), suffix_build, costs)
    atomic(out/"status.json", dict(finished=finished))
    pack(out, ARCHIVE)
    print(f"{'Finished' if finished else 'Paused'}: {out/ARCHIVE}", flush=True)
    if not finished:
        sys.exit(3)


if __name__ == "__main__":
    main()
