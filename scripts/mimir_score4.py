"""Score MimirDraft test 4 (32B target on a GB10).  usage: mimir_score4.py RESULTS (zip or folder) --out DIR

Intervals: bootstrap over the 100 main prompts, paired, stratified by dataset. The forecast is recomputed from the calibration
rows and must equal the locked file. When another process used the GPU in more than 10% of the monitor samples taken while
prompts ran, the predictions on time (P114, P132, P134) get no verdict; counts of calls do not depend on it."""

import argparse
from calendar import timegm
import csv
from datetime import datetime
from hashlib import sha256
import io
import json
from pathlib import Path
from time import strptime
from zipfile import ZipFile

import mimir_score
from mimir_score import TARGET, export, load, table
from mimir_score3 import Units

DRAFTED = ("fixed32", "fixed64", "bucket64_drafts", "mimir32", "mimir64")
PAIRS = (("mimir64", TARGET), ("mimir64", "fixed32"), ("mimir64", "fixed64"), ("mimir64", "bucket64_drafts"), ("mimir32", "fixed32"), ("fixed64", "fixed32"))
FULL = 100


def text(source, name):
    source = Path(source)
    if source.is_dir():
        return (source/name).read_text() if (source/name).is_file() else None
    with ZipFile(source) as z:
        return z.read(name).decode() if name in z.namelist() else None


def shared_gpu(monitor, rows, lock):
    """Share of monitor samples inside the main prompts that show another GPU process; None without samples.
    The monitor writes local time; forecast_lock.json holds that machine's offset from UTC."""
    if not monitor or not rows or not lock:
        return None
    first, last = rows[0]["clock"][0], rows[-1]["clock"][1]
    offset = datetime.strptime(json.loads(lock)["written_at"], "%Y-%m-%d %H:%M:%S %z").utcoffset().total_seconds()
    inside = [r for r in csv.DictReader(io.StringIO(monitor)) if first <= timegm(strptime(r["time"], "%Y-%m-%d %H:%M:%S")) - offset <= last]
    return sum(bool(r["foreign_gpu_procs"]) and not r["foreign_gpu_procs"].startswith("nvidia-smi failed") for r in inside) / len(inside) if inside else None


def score(phases, manifest, locked=None, monitor=None, lock=None):
    from mimir_gb10 import forecast
    mimir_score.NEAR_TIE = manifest["near_tie"]
    calib, rows = phases["calib"], phases["main"]
    planned = forecast(calib)
    if locked is not None:
        assert json.loads(locked) == planned, "forecast.json does not follow from the calibration rows"
    out = dict(prompts={k: len(v) for k, v in phases.items()}, dtype=manifest["dtype"], near_tie=manifest["near_tie"], forecast=planned,
               other_gpu_process_share=shared_gpu(monitor, rows, lock))
    if not rows:
        return out | dict(verdicts={}, next="Chưa có câu nào của pha chính.")
    gold = {r["id"]: list(r["runs"][TARGET]["tokens"]) for r in rows}
    units = Units(rows, "main")
    pairs = {f"{a} vs {b}": units.pair(a, b) for a, b in PAIRS}
    out |= dict(table=table(rows, gold), ratios={k: v[0] for k, v in pairs.items()}, drafter_calls_saved_pct={k: v[1] for k, v in pairs.items() if v[1]},
                output_differences={k: mimir_score.largest_gap(phases[k], "outputs") for k in phases})
    t = out["table"]
    out["forecast_error"] = {a: dict(speed_pct=round(100 * (planned["arms"][a]["speed_vs_target"] * t[a]["ms_per_token"] / t[TARGET]["ms_per_token"] - 1), 2),
                                     drafter_share_points=round(100 * (planned["arms"][a]["drafter_time_share"] - t[a]["drafter_time_share"]), 2)) for a in DRAFTED}
    out["gain_error_points"] = round(100 * (planned["gain_mimir64_vs_fixed32"] - out["ratios"]["mimir64 vs fixed32"][0]), 2)
    verdict = {}
    if len(rows) == FULL:
        verdict["P133"] = out["drafter_calls_saved_pct"]["mimir64 vs fixed32"][1] > 8
        verdict["P135"] = not any(d["above"] for d in out["output_differences"].values())
        if (out["other_gpu_process_share"] or 0) <= .1:
            verdict["P114"] = all(abs(e["speed_pct"]) <= 10 and abs(e["drafter_share_points"]) <= 5 for e in out["forecast_error"].values())
            verdict["P132"] = t["fixed32"]["drafter_time_share"] < .30
            verdict["P134"] = abs(out["gain_error_points"]) <= 2
    out["verdicts"] = {k: bool(v) for k, v in sorted(verdict.items())}
    out["next"] = ("Chưa đủ 100 câu." if len(rows) < FULL else "GPU bị dùng chung quá 10% thời gian: không chấm các dự đoán về thời gian." if len(verdict) < 5 else
                   "Mọi dự đoán đều đứng." if all(verdict.values()) else "Hỏng: " + ", ".join(k for k, v in out["verdicts"].items() if not v) + ".")
    return out


def markdown(s):
    ci = lambda v, d=3: f"{v[0]:.{d}f} [{v[1]:.{d}f}; {v[2]:.{d}f}]".replace(".", ",")  # noqa: E731
    lines = ["# MimirDraft, test 4: target 32B trên GB10", "", f"Hiệu chỉnh {s['prompts']['calib']}/20 câu, pha chính {s['prompts']['main']}/100 câu. "
             f"Target chạy {s['dtype']['target']}. {s['next']}", ""]
    if "table" not in s:
        return "\n".join(lines)
    share = s["other_gpu_process_share"]
    lines += ["Tiến trình GPU khác xuất hiện ở " + ("(không có số liệu)" if share is None else f"{100*share:.1f}% số mẫu") + ".", "",
              "| Cấu hình | token/giây | lượt drafter /100 | lượt target /100 | tỉ trọng drafter | ms mỗi lượt drafter | khớp target |", "|---|---|---|---|---|---|---|"]
    lines += [f"| {a} | {t['tokens_per_second']} | {t['drafter_calls_per_100']} | {t['target_calls_per_100']} | {t['drafter_time_share']} | {t['ms_per_drafter_call']} | "
              f"{t['same_output_as_target']} |" for a, t in s["table"].items()] + ["", "| Cặp | Nhanh hơn (lần), CI 95% | Lượt drafter bớt (%) |", "|---|---|---|"]
    lines += [f"| {k} | {ci(v)} | {ci(s['drafter_calls_saved_pct'][k], 1) if k in s['drafter_calls_saved_pct'] else '–'} |" for k, v in s["ratios"].items()]
    lines += ["", "| Cấu hình | Dự báo tốc độ so với target | Sai (%) | Dự báo tỉ trọng drafter | Sai (điểm) |", "|---|---|---|---|---|"]
    lines += [f"| {a} | {s['forecast']['arms'][a]['speed_vs_target']:.3f} | {e['speed_pct']} | {s['forecast']['arms'][a]['drafter_time_share']:.3f} | {e['drafter_share_points']} |"
              for a, e in s["forecast_error"].items()]
    lines += ["", f"Lợi của mimir64 so với fixed32: dự báo {s['forecast']['gain_mimir64_vs_fixed32']:.3f}, sai {s['gain_error_points']} điểm.",
              f"Lệch output ở pha chính: {s['output_differences']['main']['differences']} chỗ, chênh logit lớn nhất {s['output_differences']['main']['largest']} (ngưỡng {s['near_tie']}).",
              "", "| Dự đoán | Kết quả |", "|---|---|"] + [f"| {k} | {'đứng' if v else 'hỏng'} |" for k, v in s["verdicts"].items()]
    return "\n".join(lines) + "\n"


def write(source, out):
    phases, manifest = load(source, ("calib", "main"))
    locked = text(source, "forecast.json")
    result = score(phases, manifest, locked, text(source, "monitor.csv"), text(source, "forecast_lock.json"))
    if locked:
        result["forecast_sha256"] = sha256(locked.encode()).hexdigest()
    out.mkdir(parents=True, exist_ok=True)
    (out/"scores.json").write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n")
    (out/"report.md").write_text(markdown(result))
    export(phases, out, {None: []})
    print(markdown(result))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    write(args.results, args.out)


if __name__ == "__main__":
    main()
