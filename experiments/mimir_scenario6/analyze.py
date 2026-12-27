"""CPU analyses behind scenario 6 (no model).  usage: PYTHONPATH=scripts:src:experiments/recall_2026_12_24 python analyze.py WORK_DIR
Writes summary.json beside this file.

policies  drafter calls of the five 64-node policies on the same drafts. math, code, llama: the sets the policies' numbers were chosen
          on; dev, spec: fixed 16-token drafts of other prompts; holdout: drafts cut by the stop rule of fixed32 (export_holdout.py).
readings  the tuned fixed policy when a lookup backs off to one or two shorter keys instead of all of them.
stop      tokens per ms of two stop rules, per token (TOKEN_TAU) and at the end of a drafter call, on the 200 math prompts.
          Each logged round of 16 drafted tokens is one sample: survival S from Q's logged top 8 up to the first mismatch, after it from
          hazards drawn at random among logged ones after a mismatch; calls from a MimirDraft 64 replay; costs fitted on session 3.
          Hedge nodes are left out, for both rules."""
import csv
import json
import math
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LOGS = ROOT/"experiments/recall_2026_12_24"
SETS = ("math", "code", "llama", "dev", "spec", "holdout")
POLICIES = {"fixed64": ["policy=fixed"], "tuned64": ["policy=tuned"], "bucket64_drafts": ["policy=bucket", "draft_prior=.25"],
            "mimir64": ["policy=recall"], "mimirx64": ["policy=mimirx"]}
RULE = "TUNED{8, 1.5, .6, 8, .85, 16}"
TAUS = (.3, .4, .5, .55, .6, .65, .7, .8)


def build(work, name, steps=8):
    folder, header = work/name, (ROOT/"scripts/mimir_tree.hpp").read_text()
    folder.mkdir(parents=True, exist_ok=True)
    assert header.count(RULE) == 1
    (folder/"mimir_tree.hpp").write_text(header.replace(RULE, RULE.replace(".6, 8,", f".6, {steps},")))
    (folder/"replay.cpp").write_text((LOGS/"recall_replay.cpp").read_text().replace("../../scripts/mimir_tree.hpp", "mimir_tree.hpp"))
    subprocess.run(["g++", "-O3", "-march=native", "-std=c++17", str(folder/"replay.cpp"), "-o", str(folder/"replay")], check=True)


def replay(work, binary, data, options):
    prefix = work/f"{binary}_{data}_{options[0].split('=')[1]}"
    subprocess.run([str(work/binary/"replay"), str(work/f"{data}.txt"), str(prefix), "width=64", f"vocab={128256 if data == 'llama' else 151936}", *options], check=True)
    rows = list(csv.DictReader(open(f"{prefix}.csv")))
    calls = np.array([int(r["calls"]) for r in rows])
    return calls, sum(float(r["build_ms"]) + float(r["learn_ms"]) for r in rows) * 1000 / calls.sum(), prefix


def more(a, b, draw):
    """% more calls of a than of b, 95% bootstrap interval over prompts"""
    lo, hi = np.percentile(100 * (a[draw].sum(1) / b[draw].sum(1) - 1), [2.5, 97.5])
    return [round(float(x), 2) for x in (100 * (a.sum() / b.sum() - 1), lo, hi)]


def policies(work):
    out, rng = {}, np.random.default_rng(0)
    for data in SETS:
        group = np.array([p["group"] for p in json.loads((work/f"{data}.prompts.json").read_text())])
        draw = np.concatenate([rng.choice(np.flatnonzero(group == g), (10_000, (group == g).sum())) for g in np.unique(group)], 1)
        n = {p: replay(work, "engine", data, o) for p, o in POLICIES.items()}
        near = {f"back_off_{k}": replay(work, f"steps{k}", data, POLICIES["tuned64"])[0] for k in (1, 2)}
        c = {p: v[0] for p, v in n.items()}
        out[data] = dict(prompts=len(group), calls={p: int(v.sum()) for p, v in c.items()}, cpu_us_per_call={p: round(v[1]) for p, v in n.items()},
                         more_calls_pct={"tuned64 vs mimir64": more(c["tuned64"], c["mimir64"], draw), "mimirx64 vs tuned64": more(c["mimirx64"], c["tuned64"], draw),
                                         "mimirx64 vs mimir64": more(c["mimirx64"], c["mimir64"], draw), "bucket64_drafts vs mimir64": more(c["bucket64_drafts"], c["mimir64"], draw),
                                         "fixed64 vs mimir64": more(c["fixed64"], c["mimir64"], draw)},
                         readings_vs_mimir64_pct={k: more(v, c["mimir64"], draw) for k, v in near.items()})
        print(data, json.dumps(out[data]), flush=True)
    return out


def members(path, start):
    with ZipFile(ROOT/path) as z:
        return [json.loads(z.read(n)) for n in sorted(z.namelist()) if n.startswith(start) and n.endswith(".json")]


def stop(work):
    from frontier_e2e_core import Handoff
    hazard = Handoff().hazard
    gpu = [r["runs"]["mimir64"]["counts"] for r in members("experiments/mimir_session3/mimir_session3.zip", "holdout/")]
    x = {k: np.array([c[k] for c in gpu], float) for k in ("rounds", "draft_tokens", "verify_ms", "draft_ms", "draft_forwards")}
    (verify, token), q = np.linalg.lstsq(np.c_[x["rounds"], x["draft_tokens"]], x["verify_ms"], rcond=None)[0], x["draft_ms"].sum() / x["draft_forwards"].sum()
    rows = members("experiments/archive/full_eval_results_placement.zip", "rows/")
    after = [hazard(h) for r in rows for a in ("fuse_stop", "fuse_stop+mem_all", "fixed2_stop", "fixed2_stop_w64")
             for d in r["runs"][a]["rounds"] for h in d["hazard_x"][d["main_accepted"] + 1:]]
    prefix, packets = replay(work, "engine", "math", ["policy=recall", "calls=1"])[2], {}
    for c in map(json.loads, open(f"{prefix}.calls.jsonl")):
        packets.setdefault((c["prompt"], c["round"]), []).append(len(c["losses"]))
    rng, sample = np.random.default_rng(1), []
    for i, r in enumerate(rows):
        top, run = r["annotation"]["q_top8"], r["runs"]["fuse_only+mem_all"]
        if run["tokens"] != r["runs"]["target_ar"]["tokens"]:       # Q was logged on the target's output
            continue
        for j, d in enumerate(run["rounds"]):
            h = []
            for t, tok in enumerate(d["draft"]):
                at = d["offset"] + t
                known = t <= d["main_accepted"] and at < len(run["tokens"])
                h.append(hazard(Handoff.features_of(tok, top["ids"][at], top["logprobs"][at])) if known else float(rng.choice(after)))
            sample.append((d["main_accepted"], len(d["draft"]), np.cumprod(1 - np.array(h)), np.cumsum(packets[i, j])))

    def rate(rule, tau=0.):
        tokens = ms = 0
        for accepted, n, S, ends in sample:
            cut = next((t + 1 for t in range(n) if S[t] < tau), n) if rule == "token" else next((int(e) for e in ends if S[e - 1] < tau), n)
            tokens += min(accepted, cut) + 1
            ms += (np.searchsorted(ends, cut) + 1) * q + verify + token * cut
        return tokens / ms
    base = rate("token")
    out = dict(rounds=len(sample), ms=dict(drafter_call=round(q, 1), target_call=round(verify, 1), per_draft_token=round(token, 2)),
               speed_over_no_stop={rule: {str(t): round(float(rate(rule, t) / base), 3) for t in TAUS} for rule in ("token", "end_of_call")})
    print(json.dumps(out), flush=True)
    return out


def main():
    work = Path(sys.argv[1]).resolve()
    for script in (LOGS/"export_logs.py", HERE/"export_holdout.py"):
        subprocess.run([sys.executable, str(script), str(work)], check=True, stdout=subprocess.DEVNULL)
    for name, steps in (("engine", 8), ("steps1", 1), ("steps2", 2)):
        build(work, name, steps)
    result = dict(policies=policies(work), stop=stop(work))
    (HERE/"summary.json").write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
