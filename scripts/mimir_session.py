"""MimirDraft, Kaggle session 1: Qwen2.5-1.5B -> 7B, 200 math prompts, FP16, greedy, up to 256 new tokens.

  speed  test 1: target alone and nine tree arms with the cost stop rule and hedge nodes
  noise  test 2: eight tree arms (W32) whose drafts always run to 16 tokens, with 0, 1 or 4 useless stores

Every tree arm uses the C++ engine of mimir_engine.py, each with its own memory, weights and stop-rule state, all starting
from the same 16 + 3,000 texts. Arms run in a Williams order inside each prompt. All inputs come from this repository.
After the first four prompts of each phase the run checks itself (`check`); an error stops it in the first phase and is
reported in the second.
Predictions: docs/MEMORY_E2E_PREDICTIONS.vi.md, P106-P110, P115, P116. Scoring: mimir_score.py.
Exit code 3: paused at the time budget; run again with --resume."""

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter, time
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = "mimir_session1.zip"
LIMIT = 256
NEAR_TIE = .125
TARGET = "target_ar"
RECYCLING = "token_recycling"
LEARNERS = ("mimir", "select")      # kinds whose weights are saved and must move


def workload():
    """(prompts [(id, dataset, tokens)], the 16 seed + 3,000 store texts, EOS ids, model revisions, dev weights)"""
    with ZipFile(ROOT/"experiments/specbench/specbench_checkpoint.zip") as z:
        manifest, texts = json.loads(z.read("manifest.json")), json.loads(z.read("corpus_tokens.json"))
    with ZipFile(ROOT/"experiments/archive/full_eval_results_placement.zip") as z:
        math = json.loads(z.read("manifest.json"))
    assert set(manifest["eos"]) == set(math["eos"]) and len(math["prompts"]) == 200
    assert all(math["models"][name] == revision for name, revision in manifest["models"].items())
    assert (len(texts["seeds"]), len(texts["corpus"])) == (16, 3000)
    weights = json.loads((ROOT/"configs/mimir_dev_weights.json").read_text())["weights"]
    return ([(p["id"], p["dataset"], p["prompt_tokens"]) for p in math["prompts"]], texts["seeds"] + texts["corpus"],
            set(manifest["eos"]), manifest["models"], weights)


def pack(out, archive=ARCHIVE):
    from benchmark_full_eval import atomic_bytes
    from io import BytesIO
    buffer = BytesIO()
    with ZipFile(buffer, "w", ZIP_DEFLATED, compresslevel=3) as z:
        for path in sorted(p for p in out.rglob("*") if p.is_file() and p.suffix in (".json", ".csv", ".md", ".jsonl", ".log", ".npz")):
            z.write(path, path.relative_to(out).as_posix())
    atomic_bytes(out/archive, buffer.getvalue())


def save_recycling(out, name, count, adjacency):
    """Token Recycling keeps P's top-8 per token across requests; no log can rebuild it. `count`: requests seen."""
    from benchmark_full_eval import atomic_bytes
    from io import BytesIO
    import numpy as np
    rows, buffer = np.flatnonzero(adjacency.any(1)), BytesIO()
    np.savez_compressed(buffer, count=count, rows=rows, values=adjacency[rows])
    (out/"state").mkdir(exist_ok=True)
    atomic_bytes(out/f"state/{name}.npz", buffer.getvalue())


def load_recycling(out, name, count, adjacency):
    import numpy as np
    with np.load(out/f"state/{name}.npz", allow_pickle=False) as z:
        # saved just before the prompt's JSON: a session killed in between is one request ahead, which is harmless
        assert int(z["count"]) in (count, count + 1), f"{name}: Token Recycling state is for another prompt"
        adjacency[z["rows"]] = z["values"]


def draft_difference(a, b):
    """First place where two fixed-horizon runs draft another token: (offset, position in the draft), "output" when the
    target's text parted first, "stop" when one draft ends earlier, None when every draft is the same."""
    for x, y in zip(a["rounds"], b["rounds"]):
        if x["offset"] != y["offset"]:
            return "output"
        if tuple(x["draft"]) != tuple(y["draft"]):
            k = next((i for i, (s, t) in enumerate(zip(x["draft"], y["draft"])) if s != t), None)
            return (x["offset"], k) if k is not None else "stop"
        if tuple(x["emitted"]) != tuple(y["emitted"]):
            return "output"
    return None


def compare(prompt, runs, target, base_arm, q, p, among=None, output=True):
    """Output against the target's; with `base_arm` also the drafts of the arms `among` (default: all) against its own. Untimed."""
    from benchmark_full_eval import p_choice
    from benchmark_retrieval_tree_100 import first_difference
    outputs, drafts = {}, {}
    for arm, run in runs.items() if output else ():
        at = first_difference(target, run["tokens"])
        if arm != TARGET and at is not None:
            inside = at < min(len(target), len(run["tokens"]))
            outputs[arm] = p_choice(p, prompt, target, run["tokens"], at) if inside else dict(position=at)
    if base_arm:
        base = runs[base_arm]
        for arm in among or runs:
            run = runs[arm]
            at = draft_difference(base, run)
            if at in ("output", "stop"):
                drafts[arm] = dict(after=at)
            elif at is not None:
                offset, k = at
                pair = [next(tuple(r["draft"]) for r in x["rounds"] if r["offset"] == offset) for x in (base, run)]
                drafts[arm] = dict(offset=offset, **p_choice(q, list(prompt) + list(base["tokens"][:offset]), *pair, k))
    return outputs, drafts


def gaps(rows):
    return [(row["id"], arm, abs(d["reference_minus_other"])) for row in rows for part in ("outputs", "drafts")
            for arm, d in row[part].items() if "reference_minus_other" in d]


def check(name, rows, configs, initial, fatal=None):
    """Stop early on errors that would spoil the session."""
    problems = [f"{i} {arm}: logit gap {g:.3f} at the first difference" for i, arm, g in gaps(rows) if g > NEAR_TIE]
    for arm, cfg in configs.items():
        if max(c[1] for r in rows for c in r["runs"][arm]["calls"]) > cfg.width:
            problems.append(f"{arm}: more than {cfg.width} tree nodes")
        if cfg.kind.startswith(LEARNERS):
            moved = rows[-1]["weights"][arm] != initial[arm]
            if moved != (cfg.lr > 0):
                problems.append(f"{arm}: weights {'moved' if moved else 'did not move'}")
    if problems and (name != "noise" if fatal is None else fatal):  # where hours of finished work come first: report, never stop
        raise RuntimeError(f"{name}: check after {len(rows)} prompts failed\n" + "\n".join(problems))
    if problems:
        print(f"WARNING, {name}: check after {len(rows)} prompts found\n" + "\n".join(problems), flush=True)
        return
    print(f"{name}: check after {len(rows)} prompts passed; {len(gaps(rows))} near-tie differences", flush=True)


def phase(out, name, prompts, configs, build, q, p, eos, limit, left, targets=None, check_after=4,
          base_arm="fixed_0", fatal=None, archive=ARCHIVE, recycling=False, public=None, same_drafts=(), rule=None):
    """Run one JSON per prompt. `targets`: the target's outputs by prompt, or None to run the target as an arm.
    With `targets`, drafts are compared with those of `base_arm`. `fatal`: whether a failed check stops the run.
    `recycling`: add Token Recycling, its matrix kept across requests as in its paper.
    `public`: published baselines beside the target (mimir_session5.Public), with the state they keep across requests.
    `rule`: makes the stop-rule state of an arm from its configuration (default: Handoff with the arm's mode).
    `same_drafts`: arms whose drafts must be the same after the same text; they are compared with the first one. Or a tuple of such groups.
    Returns the rows, or None when the time budget ends first."""
    from benchmark_full_eval import RunState, arm_order, make_infer
    from benchmark_online_corpus import atomic
    from frontier_e2e_core import DRAFT, Handoff
    from mimir_engine import run
    folder = out/name
    folder.mkdir(parents=True, exist_ok=True)
    target_only = [*([TARGET] if targets is None else []), *([RECYCLING] if recycling else []),
                   *(public.arms if public else [])]     # arms that make_infer runs
    assert not (recycling and public)
    arms = [*target_only, *configs]
    shared = public.state if public else RunState()
    if recycling:
        from related_baselines import TokenRecyclingProposer
        shared.recycling = TokenRecyclingProposer(p.config.vocab_size)
    done = sorted(folder.glob("*.json"))
    assert [f.name for f in done] == [f"{i:03d}.json" for i in range(len(done))]
    rows = [json.loads(f.read_bytes()) for f in done]
    if len(rows) == len(prompts):
        return rows
    engines = {arm: build(cfg) for arm, cfg in configs.items()}
    initial = {arm: e.weights() for arm, e in engines.items()}
    states = {arm: (rule(cfg) if rule else Handoff(mode=cfg.stop)) if cfg.stop else None for arm, cfg in configs.items()}
    for (pid, _, prompt), row in zip(prompts, rows):        # bring every arm back to where the earlier session stopped
        assert row["id"] == pid and set(row["runs"]) == set(arms)
        for arm, e in engines.items():
            e.replay(prompt, row["runs"][arm], DRAFT, limit)
    if rows:
        for arm, e in engines.items():
            assert e.weights() == rows[-1]["weights"].get(arm, []), f"{arm}: the replayed weights differ from the saved ones"
            if states[arm]:
                states[arm].load(rows[-1]["handoff"][arm])
                assert not hasattr(states[arm], "ybars") or states[arm].ybars == e.means, f"{arm}: the means of tokens per call differ from those of the log"
        if recycling:
            load_recycling(out, name, len(rows), shared.recycling.adj)
        if public:
            public.load(out, name, prompts, rows)
        print(f"{name}: resumed after {len(rows)} prompts", flush=True)
    infer = make_infer(q, p, eos, limit, shared, measure=False, rest_mem=public.rest if public else None)
    others = getattr(public, "others", {})       # arms with a decoding loop of their own: name -> function of the prompt
    slowest = 0.
    for i, (pid, dataset, prompt) in enumerate(prompts):
        if i < len(rows):
            continue
        if left() < max(120., 2 * slowest):
            return None
        stamp, began = perf_counter(), round(time(), 1)
        order = arm_order(i, arms, balanced=True)
        runs = {arm: others[arm](prompt) if arm in others else infer(prompt, None, arm) if arm in target_only else run(q, p, prompt, engines[arm], eos, limit, states[arm])
                for arm in order}
        target = runs[TARGET]["tokens"] if targets is None else targets[pid]
        groups = same_drafts if not same_drafts or isinstance(same_drafts[0], tuple) else (same_drafts,)
        outputs, drafts = compare(prompt, runs, target, base_arm if targets is not None and not groups else None, q, p, same_drafts)
        for group in groups:
            drafts |= compare(prompt, {a: runs[a] for a in group}, target, group[0], q, p, output=False)[1]
        row = dict(id=pid, dataset=dataset, clock=[began, round(time(), 1)], order=order, runs=runs, outputs=outputs, drafts=drafts,
                   weights={arm: e.weights() for arm, e in engines.items() if configs[arm].kind.startswith(LEARNERS)},
                   handoff={arm: s.state() for arm, s in states.items() if s})
        if recycling:
            save_recycling(out, name, i + 1, shared.recycling.adj)
        if public:
            public.save(out, name, i + 1)
        atomic(folder/f"{i:03d}.json", row)
        rows.append(json.loads((folder/f"{i:03d}.json").read_bytes()))
        slowest = max(slowest, perf_counter() - stamp)
        if len(rows) == check_after:
            check(name, rows, configs, initial, fatal)
        if i % 10 == 9 or i + 1 == len(prompts):
            pack(out, archive)
            speed = {a: round(sum(r["runs"][a]["counts"]["wall_ms"] for r in rows) / sum(len(r["runs"][a]["tokens"]) for r in rows), 1) for a in arms}
            print(f"{name} {i+1}/{len(prompts)} ms/token {speed}; {left()/3600:.1f} h left", flush=True)
    return rows


def experiment(out, prompts, documents, eos, dev_weights, q, p, limit, left):
    from mimir_engine import NOISE, SPEED, Engine
    vocab = q.config.vocab_size

    def build(cfg):
        return Engine(cfg, eos, vocab, documents, dev_weights)
    speed = phase(out, "speed", prompts, SPEED, build, q, p, eos, limit, left)
    if speed is None:
        return False
    targets = {r["id"]: r["runs"][TARGET]["tokens"] for r in speed}
    return phase(out, "noise", prompts, NOISE, build, q, p, eos, limit, left, targets) is not None


def restore(out, source, phases=("speed", "noise")):
    """source: an earlier session ZIP, or the folder Kaggle unpacked it into."""
    if source.is_dir():
        files = {p.relative_to(source).as_posix(): p.read_bytes() for p in source.rglob("*") if p.suffix in (".json", ".npz")}
    else:
        with ZipFile(source) as z:
            files = {n: z.read(n) for n in z.namelist() if n.endswith((".json", ".npz"))}
    for name, raw in files.items():
        if name != "manifest.json" and name.split("/")[0] not in phases:
            continue
        target = (out/name).resolve()
        if out.resolve() not in target.parents:
            raise ValueError(f"Unexpected member {name}")
        if name.endswith(".json"):
            json.loads(raw)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)


def main():
    started = perf_counter()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--hours", type=float, default=11.)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    from dataclasses import asdict
    import torch
    import transformers
    from huggingface_hub import snapshot_download
    from threadpoolctl import threadpool_limits
    from benchmark_full_eval import RunState, make_infer
    from benchmark_online_corpus import atomic, canonical
    from suffix_lab.runtime import load_model, load_target
    import device_profile
    from frontier_e2e_core import Handoff
    from mimir_engine import NOISE, SPEED, Engine, library, run

    devices = device_profile.check(torch)
    library()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    prompts, documents, eos, models, weights = workload()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    if args.resume:
        restore(out, args.resume)
    manifest = json.loads(canonical(dict(
        protocol="mimir-session1-v1", revision=args.revision, models=models, limit=LIMIT, prompts=[i for i, _, _ in prompts],
        arms=dict(speed={TARGET: None, **{a: asdict(c) for a, c in SPEED.items()}}, noise={a: asdict(c) for a, c in NOISE.items()}),
        noise_seed=1, order="Williams", devices=devices, torch=str(torch.__version__), transformers=transformers.__version__,
        cuda=torch.version.cuda, dtype="float16")))
    path = out/"manifest.json"
    if path.is_file() and json.loads(path.read_bytes()) != manifest:
        raise ValueError("The resumed results come from different code, prompts or hardware")
    atomic(path, manifest)
    drafter, target = sorted(models, key=lambda name: "7B" in name)
    paths = {name: snapshot_download(name, revision=models[name], allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"])
             for name in models}
    q = load_model(paths[drafter], device_profile.drafter_device())
    p, _, _ = load_target(paths[target], dict(target_precision="fp16", target_gpu0_layers=18,
                                              exclude_inter_gpu_transfer_time=False, single_device=device_profile.single()))
    with torch.inference_mode(), threadpool_limits(limits=2):
        prompt = prompts[0][2]          # untimed warm-up of every arm, on memories that are thrown away
        make_infer(q, p, eos, 24, RunState(), measure=False)(prompt, None, TARGET)
        for cfg in (*SPEED.values(), *NOISE.values()):
            run(q, p, prompt, Engine(cfg, eos, q.config.vocab_size, documents[:16], weights), eos, 24, Handoff(mode=cfg.stop) if cfg.stop else None)
        print(f"Ready after {(perf_counter()-started)/60:.1f} min", flush=True)
        finished = experiment(out, prompts, documents, eos, weights, q, p, LIMIT, lambda: args.hours*3600 - (perf_counter()-started))
    atomic(out/"status.json", dict(finished=finished))
    pack(out)
    print(f"{'Finished' if finished else 'Paused'}: {out/ARCHIVE}", flush=True)
    if not finished:
        sys.exit(3)


if __name__ == "__main__":
    main()
