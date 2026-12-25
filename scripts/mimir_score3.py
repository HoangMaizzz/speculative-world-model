"""Score MimirDraft session 3 and write the files to hand over.  usage: mimir_score3.py RESULTS (zip or folder) --out DIR

Ratios and files as in mimir_score.py. Intervals: 10,000 bootstrap draws, stratified by dataset (holdout) or group (Spec-Bench);
the unit is a prompt, on Spec-Bench a question, so the two turns of a conversation are drawn together.
Unfinished tests are scored on their finished prompts and get no verdict."""

import argparse
import json
from pathlib import Path

import numpy as np

from mimir_score import TARGET, column, export, interval, largest_gap, load, table

NAMES = ("holdout", "spec")
FULL = dict(holdout=300, spec=280)
OURS, RECYCLING = "mimir64", "token_recycling"
BASES = dict(holdout=(TARGET, "fixed32", "fixed64", "fixed64_store.1", "bucket64_drafts", "mimir64_mixfrozen"),
             spec=(TARGET, RECYCLING, "fixed32", "fixed64", "bucket64_drafts"))


class Units:
    """Sums per bootstrap unit and the draws over units"""
    def __init__(self, rows, name, n=10_000, seed=20261224):
        ids = [r["id"].rsplit(":", 1)[0] if name == "spec" else r["id"] for r in rows]
        self.rows, self.units = rows, list(dict.fromkeys(ids))
        self.at = np.array([self.units.index(i) for i in ids])
        self.group = np.empty(len(self.units), dtype=object)
        self.group[self.at] = [r["dataset"] for r in rows]
        rng, self.w = np.random.default_rng(seed), np.zeros((n, len(self.units)))
        for g in dict.fromkeys(self.group):
            k = np.where(self.group == g)[0]
            self.w[:, k] = rng.multinomial(len(k), [1/len(k)] * len(k), n)

    def total(self, arm, field):
        return np.bincount(self.at, column(self.rows, arm, field), len(self.units))

    def pair(self, a, b, groups=None):
        """time per token of b over a's, and % fewer drafter calls per token of a than b (None when b has no drafter)"""
        keep = np.ones(len(self.units)) if groups is None else np.isin(self.group, groups).astype(float)
        x = {(arm, f): self.total(arm, f) * keep for arm in (a, b) for f in ("wall_ms", "draft_forwards", "tokens")}

        def rate(v, arm, f):
            return (v @ x[arm, f]) / (v @ x[arm, "tokens"])
        speed = interval(lambda v: rate(v, b, "wall_ms") / rate(v, a, "wall_ms"), self.w)
        if not x[b, "draft_forwards"].any():
            return speed, None
        return speed, interval(lambda v: 100 * (1 - rate(v, a, "draft_forwards") / rate(v, b, "draft_forwards")), self.w)


def summary(rows, name):
    """every table of one test"""
    units = Units(rows, name)
    parts = {"all": None} | {g: [g] for g in dict.fromkeys(units.group)}
    if name == "holdout":
        halves = dict(math=["math500", "gsm8k"], code=["humaneval", "mbpp"])
        parts |= {part: g for part, g in halves.items() if np.isin(units.group, g).any()}
    found = {part: {b: units.pair(OURS, b, g) for b in BASES[name]} for part, g in parts.items()}
    gold = {r["id"]: list(r["runs"][TARGET]["tokens"]) for r in rows}
    return dict(table=table(rows, gold), ratios={p: {b: v[0] for b, v in d.items()} for p, d in found.items()},
                drafter_calls_saved_pct={p: {b: v[1] for b, v in d.items() if v[1]} for p, d in found.items()},
                tokens_per_second={p: {a: round(float(1000 * column(sub, a, "tokens").sum() / column(sub, a, "wall_ms").sum()), 2) for a in rows[0]["runs"]}
                                   for p, g in parts.items() for sub in [[r for r in rows if g is None or r["dataset"] in g]]},
                output_differences=largest_gap(rows, "outputs"))


def score(phases):
    out, verdict, above, full = dict(prompts={k: len(v) for k, v in phases.items()}), {}, [], {n: len(phases[n]) == FULL[n] for n in NAMES}
    for name in NAMES:
        if phases[name]:
            out[name] = summary(phases[name], name)
            above += out[name]["output_differences"]["above"]
    if full["holdout"]:
        r = out["holdout"]["ratios"]["all"]
        verdict["P113"] = r["fixed32"][1] > 1.02 and r["fixed64"][1] > 1
        verdict["P127"] = r["fixed64_store.1"][1] > 1 and r["bucket64_drafts"][1] > 1
        verdict["P128"] = r["mimir64_mixfrozen"][1] > .98 and r["mimir64_mixfrozen"][2] < 1.02
    if full["spec"]:
        r = out["spec"]["ratios"]
        verdict["P112"] = r["all"][RECYCLING][1] > 1 and r["all"]["fixed64"][1] > 1
        verdict["P129"] = r["all"]["bucket64_drafts"][1] > 1
        verdict["P130"] = all(v["fixed64"][2] >= 1 for g, v in r.items() if g != "all")
    if all(full.values()) or above:
        verdict["P131"] = not above
    out["verdicts"] = {k: bool(v) for k, v in sorted(verdict.items())}
    out["next"] = ("Có chỗ lệch với chênh logit > 0,125: kiểm code trước khi dùng số liệu." if above else
                   "Mọi dự đoán đã chấm đều đứng." if verdict and all(verdict.values()) else
                   "Hỏng: " + ", ".join(k for k, v in out["verdicts"].items() if not v) + "." if verdict else "Chưa test nào đủ câu.")
    return out


def ci(v, d=3):
    return f"{v[0]:.{d}f} [{v[1]:.{d}f}; {v[2]:.{d}f}]".replace(".", ",")


def section(title, x, bases):
    """Markdown lines of one summary"""
    lines = [f"## {title}", "", "| Cấu hình | token/giây | lượt drafter /100 | lượt target /100 | tỉ trọng drafter | dựng cây, ms/lượt | học, ms/lượt | khớp target |",
             "|---|---|---|---|---|---|---|---|"]
    lines += [f"| {a} | {t['tokens_per_second']} | {t['drafter_calls_per_100']} | {t['target_calls_per_100']} | {t['drafter_time_share']} | "
              f"{t['build_ms_per_call']} | {t['learn_ms_per_call']} | {t['same_output_as_target']} |" for a, t in x["table"].items()] + [""]
    lines += ["| mimir64 nhanh hơn (lần), CI 95% | " + " | ".join(bases) + " |", "|---" * (len(bases) + 1) + "|"]
    lines += [f"| {part} | " + " | ".join(ci(v[b]) for b in bases) + " |" for part, v in x["ratios"].items()] + [""]
    calls = [b for b in bases if b in x["drafter_calls_saved_pct"]["all"]]
    lines += ["| mimir64 bớt lượt drafter (%) | " + " | ".join(calls) + " |", "|---" * (len(calls) + 1) + "|"]
    lines += [f"| {part} | " + " | ".join(ci(v[b], 1) for b in calls) + " |" for part, v in x["drafter_calls_saved_pct"].items()] + [""]
    d = x["output_differences"]
    return lines + [f"Lệch output so với target: {d['differences']} chỗ, chênh logit lớn nhất {d['largest']}.", ""]


def verdicts(s):
    return ["| Dự đoán | Kết quả |", "|---|---|"] + [f"| {k} | {'đứng' if v else 'hỏng'} |" for k, v in s["verdicts"].items()]


def markdown(s):
    lines = ["# MimirDraft, phiên 3", "", f"Số yêu cầu: {s['prompts']['holdout']}/300 (test 6, câu mới), {s['prompts']['spec']}/280 (test 5, Spec-Bench). {s['next']}", ""]
    for name, title in (("holdout", "Test 6: câu mới"), ("spec", "Test 5: Spec-Bench")):
        if name in s:
            lines += section(title, s[name], BASES[name])
    return "\n".join(lines + verdicts(s)) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    phases, _ = load(args.results, NAMES)
    if not any(phases.values()):
        raise SystemExit("No finished prompt yet")
    args.out.mkdir(parents=True, exist_ok=True)
    result = score(phases)
    (args.out/"scores.json").write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n")
    (args.out/"report.md").write_text(markdown(result))
    export(phases, args.out, {None: []})
    print(markdown(result))


if __name__ == "__main__":
    main()
