"""Forecasts for the GB10 run (P45, P46, P56), computed from a GB10 calibration pass before any E2E prompt.

The calibration pass runs the first N planned prompts (SWM_PROMPT_LIMIT, default 20) of the same suites in the same
code paths on GB10. From it come costs per call on GB10: ms per Q forward, ms per verify pass, other ms per token, per
arm. Counts per token (Q forwards, verify passes) come from the T4 sessions, which greedy decoding makes hardware
independent (P43). The forecasts are written to gb10_forecast.json and committed before the E2E pass.

- P46: ms/token of every arm on GB10 = q_T4 * (ms per Q forward)_GB10 + v_T4 * (ms per verify)_GB10 + other_GB10,
  speed = forecast(target_ar) / forecast(arm). Arms whose time is not split into draft and verify (HF generate
  baselines) are forecast by their calibration ms/token alone (flag "unsplit").
- P45: memory gain of fixed2_stop+mem_all over fixed2_stop = 1 / (1 - r * s), r = Q-forward reduction on T4,
  s = drafter share of fixed2_stop time in the GB10 calibration.
- P56: six GB10 timings plugged into scripts/eagle_gap_model.py (counts stay from T4).
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eagle_gap_model as G  # noqa: E402

ARCHIVE = "full_eval_results.zip"


def suite_rows(path, limit=None, skip=0):
    """(manifest, rows in prompt order) from a full-eval results ZIP or its folder."""
    path = Path(path)
    if path.is_dir():
        if (path/ARCHIVE).is_file():
            path = path/ARCHIVE
        else:
            manifest = json.loads((path/"manifest.json").read_text())
            by = {json.loads(p.read_text())["prompt"]: json.loads(p.read_text()) for p in (path/"rows").glob("*.json")}
            rows = [by[p["id"]] for p in manifest["prompts"] if p["id"] in by]
            return manifest, rows[skip:][:limit]
    with ZipFile(path) as z:
        manifest = json.loads(z.read("manifest.json"))
        by = {}
        for n in z.namelist():
            if n.startswith("rows/") and n.endswith(".json"):
                r = json.loads(z.read(n))
                by[r["prompt"]] = r
    rows = [by[p["id"]] for p in manifest["prompts"] if p["id"] in by]
    return manifest, rows[skip:][:limit]


def eagle_rows(path, limit=None, skip=0):
    path = Path(path)
    if path.is_dir():
        hits = sorted(path.rglob("rows.jsonl"))
        text = hits[0].read_text()
    else:
        with ZipFile(path) as z:
            text = z.read("rows.jsonl").decode()
    rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    rows.sort(key=lambda r: r.get("position", 0))
    return rows[skip:][:limit]


def totals(rows, arm):
    out = {"tokens": 0}
    for r in rows:
        run = r["runs"][arm]
        out["tokens"] += len(run["tokens"]) if "tokens" in run else run["new_tokens"]
        for k, v in run.get("counts", run).items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                out[k] = out.get(k, 0) + v
    return out


def per_call(t):
    """Costs per call from summed counters; None where the arm does not split its time."""
    split = "draft_ms" in t or "verify_ms" in t
    cq = t["draft_ms"] / t["draft_forwards"] if t.get("draft_forwards") and "draft_ms" in t else 0.
    # Target-only methods (REST, SuffixDecoding, Token Recycling) have draft time but no Q forwards: their drafting
    # (a datastore or matrix lookup) is charged per verify round instead.
    cd = t["draft_ms"] / t["rounds"] if not t.get("draft_forwards") and t.get("rounds") and "draft_ms" in t else 0.
    cv = t["verify_ms"] / t["rounds"] if t.get("rounds") and "verify_ms" in t else 0.
    other = (t["wall_ms"] - t.get("draft_ms", 0.) - t.get("verify_ms", 0.)) / t["tokens"]
    return dict(split=split, ms_per_q=cq, ms_per_verify=cv + cd, ms_per_round_lookup=cd, other_ms_per_token=other,
                ms_per_token=t["wall_ms"] / t["tokens"])


def table_forecast(t4_rows, calib_rows, arms):
    out = {}
    for arm in arms:
        t4, gb = totals(t4_rows, arm), totals(calib_rows, arm)
        c = per_call(gb)
        q_t = t4.get("draft_forwards", 0) / t4["tokens"]
        v_t = t4.get("rounds", 0) / t4["tokens"]
        forecast = q_t * c["ms_per_q"] + v_t * c["ms_per_verify"] + c["other_ms_per_token"] if c["split"] else c["ms_per_token"]
        out[arm] = dict(t4_q_per_token=q_t, t4_verify_per_token=v_t, **{f"gb10_{k}": v for k, v in c.items()},
                        forecast_ms_per_token=forecast, method="split" if c["split"] else "unsplit",
                        t4_ms_per_token=t4["wall_ms"] / t4["tokens"])
    base = out["target_ar"]["forecast_ms_per_token"]
    for arm in arms:
        out[arm]["forecast_speed_vs_target"] = base / out[arm]["forecast_ms_per_token"]
    return out


def p45(t4_rows, calib_rows, base="fixed2_stop", mem="fixed2_stop+mem_all"):
    t4b, t4m = totals(t4_rows, base), totals(t4_rows, mem)
    r = 1 - (t4m["draft_forwards"] / t4m["tokens"]) / (t4b["draft_forwards"] / t4b["tokens"])
    gb = totals(calib_rows, base)
    s = gb["draft_ms"] / gb["wall_ms"]
    return dict(r_t4=r, s_gb10_calibration=s, forecast_gain=1 / (1 - r * s))


def p56(calib_ref_rows, calib_eagle_rows):
    ar, mem = totals(calib_ref_rows, "target_ar"), totals(calib_ref_rows, "fixed2_stop+mem_all")
    nv, ea = totals(calib_eagle_rows, "naive"), totals(calib_eagle_rows, "eagle3")
    micro = dict(ms_ar_m=ar["wall_ms"] / ar["tokens"], ms_q=mem["draft_ms"] / mem["draft_forwards"],
                 ms_verify_m=mem["verify_ms"] / mem["rounds"], ms_ar_E=nv["wall_ms"] / nv["tokens"],
                 ms_head_round=ea["head_ms"] / ea["rounds"], ms_verify_E=ea["verify_ms"] / ea["rounds"])
    costs = G.from_microbench(G.T4, **micro)
    return dict(microbench_ms=micro, costs={k: getattr(costs, k) for k in costs.__dataclass_fields__},
                forecast=G.predict(costs))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--t4-table", type=Path, required=True, help="T4 table_qwen results (FUlleval_qwen.zip)")
    ap.add_argument("--t4-eagle-ref", type=Path, help="T4 eagle_ref results (full_eval_results_200_eagle.zip)")
    ap.add_argument("--calib-table", type=Path, required=True)
    ap.add_argument("--calib-eagle-ref", type=Path)
    ap.add_argument("--calib-eagle3", type=Path, help="eagle3_t4.py output (folder or ZIP with rows.jsonl)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    t4m, t4rows = suite_rows(a.t4_table)
    cm, crows = suite_rows(a.calib_table)
    res = dict(calibration_prompts=len(crows), calibration_devices=cm.get("devices"),
               calibration_revision=cm.get("revision"), t4_revision=t4m.get("revision"),
               p46_table_qwen=table_forecast(t4rows, crows, cm["arms"]), p45=p45(t4rows, crows))
    if a.calib_eagle_ref and a.calib_eagle3:
        _, rrows = suite_rows(a.calib_eagle_ref)
        res["p56"] = p56(rrows, eagle_rows(a.calib_eagle3))
        res["p56"]["prompts"] = len(rrows)
    text = json.dumps(res, indent=1, sort_keys=True)
    a.out.write_text(text)
    print(text[:3000])
    print("forecast sha256", sha256(text.encode()).hexdigest())


if __name__ == "__main__":
    main()
