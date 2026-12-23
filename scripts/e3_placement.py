"""E3 on two GPUs: one retrieval source used inside Q, offered to P, or both (e3_core.py), Qwen2.5-1.5B -> 7B, greedy.

Workloads (all token ids and stores come from this repository, nothing is attached):
  math  200 Main prompts of the placement session; source under test: the store of 3,000 earlier outputs
  sum   80 Spec-Bench CNN/DM summarization prompts; source under test: the index over the prompt
Each workload first runs its dev prompts to fix the number of side nodes for P (arm 01) and the skip threshold (arm S01),
both in favour of the P-side baselines, then runs the evaluation prompts once with every arm in a Williams order.
Exit code 3: paused at the time budget; run again with --resume e3_results.zip."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = "e3_results.zip"
LIMIT = 256
EVAL_ARMS = ("AR", "00", "10", "01", "11", "S01", "S11", "M")
NODES, KAPPAS = (4, 8, 16), (.7, 1., 1.4)
TESTED = {"math": "store", "sum": "prompt"}


def workloads():
    """{name: (dev prompts, evaluation prompts)}, plus the seed texts, the store texts and the EOS ids."""
    with ZipFile(ROOT/"experiments/specbench/specbench_checkpoint.zip") as z:
        manifest = json.loads(z.read("manifest.json"))
        texts = json.loads(z.read("corpus_tokens.json"))
        rows = [json.loads(z.read(n)) for n in z.namelist() if n.startswith("rows/")]
    with ZipFile(ROOT/"experiments/archive/full_eval_results_placement.zip") as z:
        math = json.loads(z.read("manifest.json"))
    assert set(manifest["eos"]) == set(math["eos"])
    assert all(math["models"][name] == revision for name, revision in manifest["models"].items())
    summaries = sorted((r["question_id"], r["prompt_tokens"]) for r in rows if r["group"] == "sum")
    prompts = [(p["id"], p["prompt_tokens"]) for p in math["prompts"]]
    assert len(summaries) == 80 and len(prompts) == 200 and len(texts["seeds"]) == 16 and len(texts["corpus"]) == 3000
    data = dict(math=(prompts[:20], prompts[20:120]),
                sum=([(f"sum:{i}", t) for i, t in summaries if i % 4 == 1],
                     [(f"sum:{i}", t) for i, t in summaries if i % 4 != 1]))
    return data, texts["seeds"], texts["corpus"], set(manifest["eos"]), manifest["models"]


def dev_configs(choice=None):
    from e3_core import ARMS
    if choice is None:      # side nodes for P; b0 is reported only, never chosen
        return {f"01@b{n}": replace(ARMS["01"], nodes=n) for n in (0, *NODES)}
    return {f"S01@k{k:g}": replace(ARMS["S01"], nodes=choice["nodes"], kappa=k) for k in KAPPAS}


def eval_configs(choice):
    from e3_core import ARMS
    return {name: replace(cfg, nodes=choice["nodes"], kappa=choice["kappa"]) for name, cfg in ARMS.items()}


def per_token(rows, arm):
    return sum(r["runs"][arm]["counts"]["wall_ms"] for r in rows) / sum(len(r["runs"][arm]["tokens"]) for r in rows)


def pack(out):
    from benchmark_full_eval import atomic_bytes
    from io import BytesIO
    buffer = BytesIO()
    with ZipFile(buffer, "w", ZIP_DEFLATED) as z:
        for path in sorted(out.rglob("*.json")):
            z.write(path, path.relative_to(out).as_posix())
    atomic_bytes(out/ARCHIVE, buffer.getvalue())


def restore(out, source):
    """source: an earlier e3_results.zip, or the folder Kaggle unpacked it into."""
    if source.is_dir():
        files = {p.relative_to(source).as_posix(): p.read_bytes() for p in source.rglob("*.json")}
    else:
        with ZipFile(source) as z:
            files = {n: z.read(n) for n in z.namelist()}
    for name, raw in files.items():
        target = (out/name).resolve()
        if out.resolve() not in target.parents:
            raise ValueError(f"Unexpected member {name}")
        json.loads(raw)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)


def phase(out, name, prompts, configs, extra, execute, diagnose, left, log=print):
    """Run `configs` (e3_core arms) and `extra` arms on each prompt in order; one JSON per prompt with the state after it.
    Returns the rows, or None when the time budget ends first."""
    from benchmark_full_eval import arm_order
    from benchmark_online_corpus import atomic
    from benchmark_retrieval_tree_100 import first_difference
    from e3_core import ArmState
    from frontier_e2e_core import HANDOFF, Handoff
    folder = out/name
    folder.mkdir(parents=True, exist_ok=True)
    HANDOFF.clear()
    states, rows = {arm: ArmState() for arm in configs}, []
    arms = [*extra, *configs]
    slowest = 0.
    for i, (pid, prompt) in enumerate(prompts):
        path = folder/f"{i:03d}.json"
        if path.is_file():
            row = json.loads(path.read_bytes())
            assert row["id"] == pid and set(row["runs"]) == set(arms)
            states = {arm: ArmState(**row["state"][arm]) for arm in configs}
            if "M" in row["state"]:
                HANDOFF["fixed2_stop"] = Handoff().load(row["state"]["M"])
            rows.append(row)
            continue
        if left() < max(120., 2*slowest):
            return None
        stamp = perf_counter()
        order = arm_order(i, arms, balanced=True)
        runs = {arm: execute(prompt, arm, configs.get(arm), states.get(arm)) for arm in order}
        differs, reference = {}, arms[0]
        for arm in arms[1:]:
            at = first_difference(runs[reference]["tokens"], runs[arm]["tokens"])
            if at is not None and extra:
                inside = at < min(len(runs[reference]["tokens"]), len(runs[arm]["tokens"]))
                differs[arm] = diagnose(prompt, runs[reference]["tokens"], runs[arm]["tokens"], at) if inside else dict(position=at)
        state = {arm: s.dump() for arm, s in states.items()}
        if "fixed2_stop" in HANDOFF:
            state["M"] = HANDOFF["fixed2_stop"].state()
        row = dict(id=pid, order=order, runs=runs, differs=differs, state=state)
        atomic(path, row)
        rows.append(row)
        slowest = max(slowest, perf_counter() - stamp)
        if i % 10 == 9 or i + 1 == len(prompts):
            pack(out)
            log(f"{name} {i+1}/{len(prompts)}:", {a: round(per_token(rows, a), 1) for a in arms}, f"{left()/3600:.1f} h left",
                flush=True)
    return rows


def experiment(out, data, banks, copies, eos, limit, q, p, left, names=("math", "sum")):
    from benchmark_full_eval import RunState, make_infer, p_choice
    from benchmark_online_corpus import atomic
    import e3_core
    from frontier_e2e_core import run as method
    infer = make_infer(q, p, eos, limit, RunState(), measure=False)

    def diagnose(*args):
        return p_choice(p, *args)

    for name in names:
        dev, held_out = data[name]

        def execute(prompt, arm, cfg, state, name=name):
            if arm == "AR":
                return infer(prompt, None, "target_ar")
            if arm == "M":
                return method(q, p, list(prompt), banks[True], eos, limit, "fixed2_stop")
            stores = banks if TESTED[name] == "store" else {True: banks[True], False: banks[True]}
            return e3_core.run(q, p, prompt, stores, copies, eos, limit, cfg, TESTED[name], state)

        choice = {}
        rows = phase(out, f"{name}_dev_nodes", dev, dev_configs(), (), execute, diagnose, left)
        if rows is None:
            return False
        choice["nodes_ms"] = {arm: per_token(rows, arm) for arm in dev_configs()}
        choice["nodes"] = min(NODES, key=lambda n: choice["nodes_ms"][f"01@b{n}"])
        rows = phase(out, f"{name}_dev_skip", dev, dev_configs(choice), (), execute, diagnose, left)
        if rows is None:
            return False
        choice["kappa_ms"] = {arm: per_token(rows, arm) for arm in dev_configs(choice)}
        choice["kappa"] = min(KAPPAS, key=lambda k: choice["kappa_ms"][f"S01@k{k:g}"])
        atomic(out/f"{name}_choice.json", choice)
        print(f"{name}: chosen on dev", choice, flush=True)
        if phase(out, f"{name}_eval", held_out, eval_configs(choice), ("AR", "M"), execute, diagnose, left) is None:
            return False
    return True


def stores(seeds, corpus):
    from e3_core import CopyIndex
    from frontier_e2e_core import Index
    banks, copies = {True: Index(), False: Index()}, CopyIndex()
    for doc in [*seeds, *corpus]:
        banks[True].append((), doc)
        copies.extend(doc, new=True)
    for doc in seeds:
        banks[False].append((), doc)
    for bank in banks.values():          # fill the lookup caches before any timing starts
        for key in list(bank.table):
            bank.hits(key)
    return banks, copies


def main():
    started = perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--hours", type=float, default=11.)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    import torch
    from huggingface_hub import snapshot_download
    from threadpoolctl import threadpool_limits
    from benchmark_online_corpus import atomic, canonical
    from suffix_lab.runtime import load_model, load_target
    import device_profile
    import e3_core
    from frontier_e2e_core import HANDOFF, run as method

    devices = device_profile.check(torch)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    data, seeds, corpus, eos, models = workloads()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    if args.resume:
        restore(out, args.resume)
    manifest = json.loads(canonical(dict(
        protocol="e3-placement-v1", revision=args.revision, models=models, limit=LIMIT, arms=EVAL_ARMS, nodes=NODES,
        kappas=KAPPAS, tested=TESTED, prompts={n: dict(dev=[i for i, _ in a], eval=[i for i, _ in b]) for n, (a, b) in data.items()},
        devices=devices, torch=str(torch.__version__), cuda=torch.version.cuda, dtype="float16")))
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
    banks, copies = stores(seeds, corpus)
    with torch.inference_mode(), threadpool_limits(limits=2):
        for name in data:                # untimed warm-up of every code path
            prompt = data[name][0][0][1]
            for cfg in (*e3_core.ARMS.values(), replace(e3_core.ARMS["S11"], kappa=0.)):
                e3_core.run(q, p, prompt, banks, copies, eos, 24, cfg, TESTED[name], e3_core.ArmState())
            method(q, p, list(prompt), banks[True], eos, 24, "fixed2_stop")
        HANDOFF.clear()
        print(f"Ready after {(perf_counter()-started)/60:.1f} min", flush=True)
        finished = experiment(out, data, banks, copies, eos, LIMIT, q, p, lambda: args.hours*3600 - (perf_counter()-started))
    atomic(out/"status.json", dict(finished=finished))
    pack(out)
    print(f"{'Finished' if finished else 'Paused'}: {out/ARCHIVE}", flush=True)
    if not finished:
        sys.exit(3)


if __name__ == "__main__":
    main()
