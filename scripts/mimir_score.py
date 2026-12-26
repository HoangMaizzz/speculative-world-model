"""Score MimirDraft session 1 and write the files to hand over.  usage: mimir_score.py RESULTS (zip or folder) --out DIR

Speed ratio = total ms per output token of the slower-named arm over that of the other, prefill, tree building, learning and
memory updates included. 95% intervals: bootstrap over prompts, paired across arms, stratified by dataset, 10,000 draws.
Writes scores.json, report.md, per_prompt.csv and calls.jsonl. A partial session is scored on its finished prompts."""

import argparse
import csv
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

NEAR_TIE = .125
TARGET = "target_ar"
PAIRS = (("mimir32", "fixed32"), ("mimir64", "fixed32"), ("mimir64", "fixed64_store.25"), ("mimir64", "bucket64_drafts"),
         ("mimir64", TARGET), ("mimir64", "fixed64"), ("mimir64", "fixed64_store.1"), ("mimir64", "mimir64_nolearn"),
         ("mimir64", "mimir64_devfrozen"), ("fixed64", "fixed32"))
FIELDS = ("wall_ms", "draft_ms", "verify_ms", "q_build_ms", "rank_learn_ms", "index_update_ms", "draft_forwards", "rounds",
          "draft_tokens", "accepted", "tree_nodes")


def load(source, names=("speed", "noise")):
    """{phase: rows}, manifest"""
    source = Path(source)
    if source.is_dir():
        files = {p.relative_to(source).as_posix(): p.read_bytes() for p in source.rglob("*.json")}
    else:
        with ZipFile(source) as z:
            files = {n: z.read(n) for n in z.namelist() if n.endswith(".json")}
    return ({name: [json.loads(files[n]) for n in sorted(files) if n.startswith(name + "/")] for name in names},
            json.loads(files["manifest.json"]))


def draws(rows, n=10_000, seed=20261224):
    groups, rng = np.array([r["dataset"] for r in rows]), np.random.default_rng(seed)
    w = np.zeros((n, len(rows)))
    for g in dict.fromkeys(groups):
        ids = np.where(groups == g)[0]
        w[:, ids] = rng.multinomial(len(ids), [1/len(ids)] * len(ids), n)
    return w


def column(rows, arm, field):
    return np.array([len(r["runs"][arm]["tokens"]) if field == "tokens" else r["runs"][arm]["counts"].get(field, 0.) for r in rows], float)


def interval(value, w):
    """value(weights) for the sample itself and its 95% bootstrap interval"""
    lo, hi = np.percentile(value(w), [2.5, 97.5])
    return [round(float(v), 4) for v in (value(np.ones((1, w.shape[1])))[0], lo, hi)]


def table(rows, target_tokens):
    from mimir_engine import NOISE, SPEED, SWITCH
    arms, out = [a for a in (TARGET, "token_recycling", *SPEED, "mimir64_mixfrozen", *NOISE, *(a for a in SWITCH if a not in SPEED)) if a in rows[0]["runs"]], {}
    arms += sorted(set(rows[0]["runs"]) - set(arms))
    for arm in arms:
        x = {f: column(rows, arm, f).sum() for f in (*FIELDS, "tokens")}
        calls = max(x["draft_forwards"], 1)
        out[arm] = dict(ms_per_token=round(x["wall_ms"] / x["tokens"], 3), tokens_per_second=round(1000 * x["tokens"] / x["wall_ms"], 2),
                        drafter_calls_per_100=round(100 * x["draft_forwards"] / x["tokens"], 2), target_calls_per_100=round(100 * x["rounds"] / x["tokens"], 2),
                        drafter_time_share=round(x["draft_ms"] / x["wall_ms"], 3), ms_per_drafter_call=round(x["draft_ms"] / calls, 2),
                        build_ms_per_call=round(x["q_build_ms"] / calls, 3), learn_ms_per_call=round(x["rank_learn_ms"] / calls, 3),
                        tokens_per_round=round(x["tokens"] / max(x["rounds"], 1), 3),
                        same_output_as_target=sum(list(r["runs"][arm]["tokens"]) == target_tokens[r["id"]] for r in rows))
    return out


def largest_gap(rows, part):
    found = [(abs(d["reference_minus_other"]), r["id"], arm) for r in rows for arm, d in r[part].items() if "reference_minus_other" in d]
    return dict(differences=sum(len(r[part]) for r in rows), without_gap=sum("reference_minus_other" not in d for r in rows for d in r[part].values()),
                largest=round(max(found)[0], 4) if found else 0., above=[[i, a, round(g, 4)] for g, i, a in found if g > NEAR_TIE])


def score(phases):
    out = dict(prompts={k: len(v) for k, v in phases.items()})
    speed, noise = phases["speed"], phases["noise"]
    targets = {r["id"]: list(r["runs"][TARGET]["tokens"]) for r in speed}
    w = draws(speed)
    cost = {a: (column(speed, a, "wall_ms"), column(speed, a, "tokens"), column(speed, a, "draft_forwards")) for a in speed[0]["runs"]}
    out["speed"] = dict(table=table(speed, targets), output_differences=largest_gap(speed, "outputs"),
                        ratios={f"{a} vs {b}": interval(lambda x: (x @ cost[b][0]) / (x @ cost[b][1]) / ((x @ cost[a][0]) / (x @ cost[a][1])), w) for a, b in PAIRS},
                        drafter_calls_saved_pct={f"{a} vs {b}": interval(lambda x: 100 * (1 - (x @ cost[a][2]) / (x @ cost[a][1]) / ((x @ cost[b][2]) / (x @ cost[b][1]))), w)
                                                 for a, b in PAIRS if b != TARGET})
    r = out["speed"]["ratios"]
    verdict = dict(P106=r["mimir64 vs fixed32"][1] > 1.02, P107=r["mimir64 vs fixed64"][1] > 1, P108=r["mimir64 vs mimir64_nolearn"][1] > 1,
                   P115=r["mimir64 vs fixed64_store.25"][1] > 1, P116=r["mimir64 vs bucket64_drafts"][1] > 1)
    above = out["speed"]["output_differences"]["above"]
    if noise:
        w, arms = draws(noise), list(noise[0]["runs"])
        base = {"fixed": "fixed_0", "split": "fixed_0", "mimir": "mimir_0"}
        x = {a: (column(noise, a, "draft_forwards"), column(noise, a, "tokens")) for a in arms}
        same = np.array([[a not in r["drafts"] for a in arms] for r in noise])

        def increase(a, b, keep):
            return interval(lambda v: 100 * ((v * keep @ x[a][0]) / (v * keep @ x[a][1]) / ((v * keep @ x[b][0]) / (v * keep @ x[b][1])) - 1), w)
        pairs = [(a, base[a.split("_")[0]]) for a in arms if a.split("_")[0] in base and not a.endswith("_0")]
        everywhere = np.ones(len(noise))
        out["noise"] = dict(table=table(noise, targets), output_differences=largest_gap(noise, "outputs"), draft_differences=largest_gap(noise, "drafts"),
                            same_drafts_as_fixed_0=dict(zip(arms, same.sum(0).tolist())), same_drafts_in_all_arms=int(same.all(1).sum()),
                            calls_increase_pct={f"{a} vs {b}": increase(a, b, everywhere) for a, b in pairs},
                            calls_increase_pct_same_drafts={f"{a} vs {b}": increase(a, b, same.all(1).astype(float)) for a, b in pairs} if same.all(1).any() else {})
        up = out["noise"]["calls_increase_pct"]
        verdict["P109"] = up["fixed_4 vs fixed_0"][0] >= 20 and up["mimir_4 vs mimir_0"][0] <= 4
        above = above + out["noise"]["output_differences"]["above"] + out["noise"]["draft_differences"]["above"]
        verdict["P110"] = not above
    out["verdicts"] = {k: bool(v) for k, v in sorted(verdict.items())}
    if above:
        out["next"] = "Có chỗ lệch với chênh logit > 0,125: kiểm code trước khi dùng số liệu."
    elif not verdict["P106"]:
        out["next"] = "P106 hỏng: dừng, không đưa MimirDraft vào method."
    elif not verdict["P107"]:
        out["next"] = "Chỉ P106 đứng: lợi chủ yếu do cây rộng hơn. Bàn lại trước khi chạy phiên 2."
    else:
        out["next"] = "P106 và P107 đứng: chạy tiếp phiên 2."
    return out


def markdown(s):
    ci = lambda v, d=3: f"{v[0]:.{d}f} [{v[1]:.{d}f}; {v[2]:.{d}f}]".replace(".", ",")  # noqa: E731
    lines = ["# MimirDraft, phiên 1", "", f"Số câu: {s['prompts']['speed']} (test 1), {s['prompts']['noise']} (test 2). {s['next']}", ""]
    for name, title in (("speed", "Test 1: tốc độ"), ("noise", "Test 2: nguồn nhiễu")):
        if name not in s:
            continue
        lines += [f"## {title}", "", "| Cấu hình | token/giây | lượt drafter /100 | lượt target /100 | tỉ trọng drafter | dựng cây, ms/lượt | học, ms/lượt | khớp target |",
                  "|---|---|---|---|---|---|---|---|"]
        lines += [f"| {a} | {t['tokens_per_second']} | {t['drafter_calls_per_100']} | {t['target_calls_per_100']} | {t['drafter_time_share']} | "
                  f"{t['build_ms_per_call']} | {t['learn_ms_per_call']} | {t['same_output_as_target']} |" for a, t in s[name]["table"].items()] + [""]
        if name == "speed":
            lines += ["| Cặp | Nhanh hơn (lần), CI 95% | Lượt drafter bớt (%) |", "|---|---|---|"]
            lines += [f"| {k} | {ci(v)} | {ci(s[name]['drafter_calls_saved_pct'][k], 1) if k in s[name]['drafter_calls_saved_pct'] else '–'} |" for k, v in s[name]["ratios"].items()] + [""]
        else:
            lines += ["| Cặp | Lượt drafter tăng (%), CI 95% |", "|---|---|"] + [f"| {k} | {ci(v, 2)} |" for k, v in s[name]["calls_increase_pct"].items()]
            lines += ["", f"Câu trùng bản nháp với fixed_0: {s[name]['same_drafts_as_fixed_0']}", ""]
    lines += ["| Dự đoán | Kết quả |", "|---|---|"] + [f"| {k} | {'đứng' if v else 'hỏng'} |" for k, v in s["verdicts"].items()]
    return "\n".join(lines) + "\n"


def export(phases, out, targets=None):
    """targets: the target's outputs for phases that did not run it (default: those of the speed phase)"""
    targets = targets or {r["id"]: list(r["runs"][TARGET]["tokens"]) for r in phases["speed"]}
    with (out/"per_prompt.csv").open("w", newline="") as f, (out/"calls.jsonl").open("w") as g:
        writer = csv.writer(f)
        writer.writerow(["test", "prompt", "dataset", "arm", "order", "tokens", "exact_vs_target", "same_draft", "first_diff_position", "first_diff_logit_gap", *FIELDS])
        for name, rows in phases.items():
            for r in rows:
                gold = list(r["runs"][TARGET]["tokens"]) if TARGET in r["runs"] else targets[r["id"]]
                for order, arm in enumerate(r["order"]):
                    run, d, e = r["runs"][arm], r["outputs"].get(arm, {}), r["drafts"].get(arm)
                    writer.writerow([name, r["id"], r["dataset"], arm, order, len(run["tokens"]), list(run["tokens"]) == gold,
                                     "" if TARGET in r["runs"] else e is None, d.get("position", ""), d.get("reference_minus_other", ""), *(run["counts"].get(k, 0) for k in FIELDS)])
                    if not arm.startswith("mimir"):
                        continue
                    calls = iter(run["calls"])
                    for i, rnd in enumerate(run["rounds"]):
                        for c in range(rnd["q_packets"]):
                            tokens, nodes, mass, missed, losses = next(calls)
                            g.write(json.dumps(dict(test=name, prompt=r["id"], arm=arm, round=i, call=c, nodes=nodes, width=32 if "64" not in arm else 64, mass=mass,
                                                    losses=losses, missed=missed, ends_draft=c + 1 == rnd["q_packets"])) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    phases, _ = load(args.results)
    if not phases["speed"]:
        raise SystemExit("No finished prompt yet")
    args.out.mkdir(parents=True, exist_ok=True)
    result = score(phases)
    (args.out/"scores.json").write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n")
    (args.out/"report.md").write_text(markdown(result))
    export(phases, args.out)
    print(markdown(result))


if __name__ == "__main__":
    main()
