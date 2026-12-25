"""MimirDraft test 4 (32B target on a GB10): prompts, forecast lock, resume, FP16 fallback, scoring, shell script."""
from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src"), str(ROOT/"tests")]

import mimir_engine as M  # noqa: E402
import mimir_gb10 as G  # noqa: E402
import mimir_score4 as S4  # noqa: E402
import mimir_session as X  # noqa: E402
from test_mimir import EOS, LIMIT, one_thread, setting  # noqa: E402,F401


def manifest(folder, near_tie=.125):
    (folder/"manifest.json").write_text(json.dumps(dict(near_tie=near_tie, dtype=dict(drafter="float16", target="float16"))))


def test_prompts_and_store():
    calib, main, documents, eos = G.workload()
    assert (len(calib), len(main), len(documents)) == (20, 100, 3016) and eos == {151643, 151645}
    assert [d for _, d, _ in main].count("gsm8k") == 50 and {i for i, _, _ in calib}.isdisjoint(i for i, _, _ in main)
    from mimir_score import column, load
    rows, _ = load(ROOT/"experiments/mimir_session1/mimir_session1.zip")
    chosen = {i for i, _, _ in main}
    rows = [r for r in rows["speed"] if r["id"] in chosen]
    rate = [column(rows, a, "draft_forwards").sum() / column(rows, a, "tokens").sum() for a in ("mimir64", "fixed32")]
    assert len(rows) == 100 and 1 - rate[0] / rate[1] == pytest.approx(G.CALLS_SAVED, abs=5e-4)
    assert (ROOT/"source-lock.json").read_text().count(G.REVISIONS[G.DRAFTER]) == 1


def test_run_locks_the_forecast_resumes_and_scores(setting, tmp_path, monkeypatch):  # noqa: F811
    q, p, prompts, gold, documents = setting
    monkeypatch.setattr(M, "BIG", {k: replace(v, stop="") for k, v in M.BIG.items()})
    monkeypatch.setattr(S4, "FULL", 4)
    calib, main = prompts[:2], prompts[2:]

    def go(left=lambda: 1e9):
        return G.experiment(tmp_path, calib, main, documents, EOS, q, p, LIMIT, left)
    with torch.inference_mode():
        left = iter([1e9] * 6 + [0.] * 99)          # two prompts and their progress line, then three main prompts
        assert not go(lambda: next(left)) and len(list((tmp_path/"main").glob("*.json"))) == 3
        locked = (tmp_path/"forecast.json").read_text()
        assert go() and (tmp_path/"forecast.json").read_text() == locked
    manifest(tmp_path)
    rows = [json.loads(f.read_text()) for f in sorted((tmp_path/"main").glob("*.json"))]
    assert all(run["tokens"] == gold[r["id"]] for r in rows for run in r["runs"].values()) and rows[0]["clock"][0] <= rows[0]["clock"][1]
    stamp = [time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(r["clock"][0] + 1)) for r in rows]
    head = "time,gpu_util,gpu_mem_mib,load1,cpus,foreign_gpu_procs\n"
    (tmp_path/"monitor.csv").write_text(head + f"2020-01-01 00:00:00,1,1,1,1,9:x:1\n{stamp[0]},1,1,1,1,\n")
    rows[-1]["clock"][1] += 60
    (tmp_path/"main/003.json").write_text(json.dumps(rows[-1]))
    X.pack(tmp_path, G.ARCHIVE)
    result = S4.write(tmp_path/G.ARCHIVE, tmp_path/"offline")
    assert set(result["verdicts"]) == {"P114", "P132", "P133", "P134", "P135"} and result["verdicts"]["P135"]
    assert result["other_gpu_process_share"] == 0 and len(result["forecast_sha256"]) == 64
    assert json.loads((tmp_path/"forecast_lock.json").read_text())["sha256"] == result["forecast_sha256"]
    assert len((tmp_path/"offline/per_prompt.csv").read_text().splitlines()) == 1 + 6 * 6
    monkeypatch.setenv("TZ", "Asia/Ho_Chi_Minh")    # scoring elsewhere reads the same monitor samples
    time.tzset()
    assert S4.write(tmp_path/G.ARCHIVE, tmp_path/"elsewhere")["other_gpu_process_share"] == 0
    monkeypatch.undo()
    time.tzset()
    monkeypatch.setattr(S4, "FULL", 4)
    (tmp_path/"monitor.csv").write_text(head + f"{stamp[0]},1,1,1,1,9:x:1\n")
    busy = S4.write(tmp_path, tmp_path/"busy")
    assert set(busy["verdicts"]) == {"P133", "P135"} and "dùng chung" in busy["next"]
    (tmp_path/"forecast.json").write_text(locked.replace("prompts", "prompts "))
    with pytest.raises(AssertionError, match="does not follow"):
        G.lock_forecast(tmp_path, [json.loads(f.read_text()) for f in sorted((tmp_path/"calib").glob("*.json"))])


def test_forecast_is_never_written_after_main_prompts(setting, tmp_path):  # noqa: F811
    (tmp_path/"main").mkdir()
    (tmp_path/"main/000.json").write_text("{}")
    run = {"tokens": [1] * 10, "counts": dict(wall_ms=100., draft_ms=20., verify_ms=70., draft_forwards=4, rounds=2)}
    row = dict(id="a", runs={a: run for a in (G.TARGET, "fixed32")})
    assert G.forecast([row])["gain_mimir64_vs_fixed32"] == pytest.approx(1 / (1 - .14 * .2))
    with pytest.raises(AssertionError, match="before the forecast"):
        G.lock_forecast(tmp_path, [row])


def test_fp16_overflow_falls_back_to_bf16(setting):  # noqa: F811
    _, p, prompts, _, _ = setting

    class Overflow(torch.nn.Module):
        device = p.device

        def forward(self, ids, use_cache=False):
            out = p(ids, use_cache=False)
            out.logits = out.logits * float("nan")
            return out
    used = []

    def load(path, name):
        used.append(name)
        return Overflow() if name == "float16" else p
    with torch.inference_mode():
        texts = [t for _, _, t in prompts[:2]]
        assert G.load_target("x", texts, load) == (p, "bfloat16") and used == ["float16", "bfloat16"]
        assert G.load_target("x", texts, lambda *a: p) == (p, "float16")
        with pytest.raises(SystemExit, match="unusable"):
            G.load_target("x", texts, lambda *a: Overflow())


def test_model_is_used_only_when_every_shard_is_there(tmp_path, monkeypatch):
    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *a, **k: str(tmp_path))
    (tmp_path/"config.json").write_text("{}")
    (tmp_path/"model.safetensors.index.json").write_text(json.dumps(dict(weight_map=dict(a="1.safetensors", b="2.safetensors"))))
    (tmp_path/"1.safetensors").write_bytes(b"x" * 5000)
    assert G.cached(G.BIG_TARGET) is None
    (tmp_path/"2.safetensors").write_bytes(b"y")
    assert G.cached(G.BIG_TARGET) == tmp_path
    with G.CacheDropper(tmp_path):
        pass
    assert (tmp_path/"1.safetensors").read_bytes() == b"x" * 5000


def test_shell_script_starts_reports_and_stops_only_its_own_run(tmp_path):
    root, env = tmp_path/"gb10_test4", dict(os.environ, HF_CACHE=str(tmp_path/"hf"))
    env.pop("SWM_ENV", None)
    (root/"repo").mkdir(parents=True)
    (root/"repo/REVISION.txt").write_text("abc\n")
    (root/"run_test4.sh").write_bytes((ROOT/"gb10/run_test4.sh").read_bytes())

    def call(*args):
        return subprocess.run(["bash", str(root/"run_test4.sh"), *args], env=env, capture_output=True, text=True, timeout=60)
    assert "setup trước" in call("start").stdout
    python = tmp_path/"gb10_package/env/swm/bin/python"        # environment of the older package, found by itself
    python.parent.mkdir(parents=True)
    python.write_text('#!/bin/bash\necho "$2 $3 $4"\n[ "$2" = run ] && sleep 300\nexit 0\n')
    python.chmod(0o755)
    (tmp_path/"gb10_package/env/swm/.done").touch()
    assert "Dùng lại" in call("setup").stdout
    other = subprocess.Popen(["sleep", "300"])
    try:
        assert "Đã chạy nền" in call("start").stdout
        assert "Đang chạy rồi" in call("start").stdout
        shown = call("status").stdout
        assert "Đang chạy (PID" in shown and "run --revision abc" in shown and "check" in shown
        assert "Đã dừng" in call("stop").stdout
        time.sleep(1)
        assert "Không có tiến trình" in call("status").stdout and other.poll() is None
    finally:
        call("stop")
        other.kill()
