import importlib
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"scripts"))
T4 = ROOT/"experiments/gb10/t4_reference"


class FakeCuda:
    def __init__(self, names):
        self.names = names

    def device_count(self):
        return len(self.names)

    def get_device_name(self, i):
        return self.names[i]


class FakeTorch:
    def __init__(self, names):
        self.cuda = FakeCuda(names)


def profile(monkeypatch, value, limit=None):
    monkeypatch.setenv("SWM_DEVICE", value)
    if limit is None:
        monkeypatch.delenv("SWM_PROMPT_LIMIT", raising=False)
    else:
        monkeypatch.setenv("SWM_PROMPT_LIMIT", str(limit))
    import device_profile
    return importlib.reload(device_profile)


def test_device_profiles(monkeypatch):
    dp = profile(monkeypatch, "gb10", 20)
    assert dp.single() and dp.gpu_indices() == (0,) and dp.drafter_device() == "cuda:0" and dp.prompt_limit() == 20
    assert dp.check(FakeTorch(["NVIDIA GB10"])) == ["NVIDIA GB10"]
    for bad in ([], ["Tesla T4"]):
        try:
            dp.check(FakeTorch(bad))
        except RuntimeError:
            pass
        else:
            raise AssertionError(bad)
    dp = profile(monkeypatch, "t4x2")
    assert dp.gpu_indices() == (0, 1) and dp.drafter_device() == "cuda:1" and dp.prompt_limit() is None
    assert dp.check(FakeTorch(["Tesla T4", "Tesla T4"])) == ["Tesla T4", "Tesla T4"]


def test_runner_uses_the_profile():
    src = (ROOT/"scripts/benchmark_full_eval.py").read_text()
    assert 'load_model(paths[AR], "cuda:1")' not in src and "device_profile.drafter_device()" in src
    assert "single_device=device_profile.single()" in src and "prompts = prompts[:calibration_limit]" in src
    assert 'for i in (0, 1)' not in src.split("def make_infer")[-1].split("def build_state")[0]
    assert 'config.get("single_device")' in (ROOT/"src/suffix_lab/runtime.py").read_text()


def test_forecast_reproduces_t4_from_20_prompts():
    import gb10_forecast as F
    m, rows = F.suite_rows(T4/"table_qwen_t4.zip")
    assert len(rows) == 200 and m["suite"] == "table_qwen"
    calib, rest = rows[:20], rows[20:]
    fc = F.table_forecast(rows, calib, m["arms"])
    base = F.totals(rest, "target_ar")
    for arm in m["arms"]:
        t = F.totals(rest, arm)
        measured = (base["wall_ms"] / base["tokens"]) / (t["wall_ms"] / t["tokens"])
        assert abs(fc[arm]["forecast_speed_vs_target"] / measured - 1) < 0.06, arm
    p = F.p45(rows, calib)
    assert 1.06 < p["forecast_gain"] < 1.09
    _, ref = F.suite_rows(T4/"eagle_ref_t4.zip")
    ea = F.eagle_rows(T4/"eagle3_t4.zip")
    r = F.p56(ref[:20], ea[:20])["forecast"]["ratio"]
    assert abs(r / 1.273 - 1) < 0.05


def test_driver_dry_run(tmp_path):
    (tmp_path/"repo").symlink_to(ROOT)
    env = dict(os.environ, SWM_ROOT=str(tmp_path), SWM_RESULTS=str(tmp_path/"results"))
    rev = tmp_path/"REVISION.txt"
    rev.write_text("f" * 40)
    # the driver reads repo/REVISION.txt; give it one through a copy of the driver's ROOT layout
    (tmp_path/"repo_rev").mkdir()
    import shutil
    shutil.copy(rev, ROOT/"REVISION.txt") if not (ROOT/"REVISION.txt").exists() else None
    try:
        out = {}
        for phase in ("calib", "e2e", "extra", "m5"):
            r = subprocess.run([sys.executable, str(ROOT/"gb10/gb10_driver.py"), phase, "--dry-run"], env=env,
                               capture_output=True, text=True)
            assert r.returncode == 0, r.stderr
            out[phase] = r.stdout
    finally:
        if (ROOT/"REVISION.txt").read_text().strip() == "f" * 40:
            (ROOT/"REVISION.txt").unlink()
    assert "--suite table_qwen" in out["calib"] and "eagle3_t4.py" in out["calib"] and "--limit 20" in out["calib"]
    assert "gb10_forecast.py" in out["calib"] and "calib_eagle_ref/full_eval_results.zip" in out["calib"]
    assert "--suite eagle_ref" in out["e2e"] and "eagle3_tune.py" in out["e2e"] and "--limit" not in out["e2e"]
    assert "--suite table_code" in out["extra"] and "memory_corpus_code.zip" in out["extra"]
    assert "--suite m5_llama" in out["m5"] and "memory_corpus_llama.zip" in out["m5"]
    assert "--replay-of" in out["m5"] and "m5_llama/full_eval_results.zip" in out["m5"]
    sys.path.insert(0, str(ROOT/"gb10"))
    import gb10_driver as D
    assert D.env_for(20)["SWM_PROMPT_LIMIT"] == "20" and D.env_for()["SWM_DEVICE"] == "gb10"
    assert "SWM_PROMPT_LIMIT" not in D.env_for()


def test_monitor_flags_a_foreign_gpu_process(tmp_path, monkeypatch):
    import os, stat, time as _t
    sys.path.insert(0, str(ROOT/"gb10"))
    import gb10_driver as G
    fake = tmp_path/"nvidia-smi"
    fake.write_text("#!/bin/sh\ncase \"$1\" in --query-gpu*) echo '87, 40000';; *) echo \"$OWN, python3, 9000\"; echo '424242, other_job, 30000';; esac\n")
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    monkeypatch.setenv("OWN", str(os.getpid()))
    snap = G.gpu_snapshot(G._tree(os.getpid()))
    assert snap["gpu_util"] == "87" and snap["foreign_gpu_procs"] == "424242:other_job:30000"
    monkeypatch.setattr(G, "MONITOR_S", 0.05)
    m = G.Monitor(tmp_path/"monitor.csv", os.getpid()); m.start(); _t.sleep(0.3); m.stop.set(); m.join()
    rows = (tmp_path/"monitor.csv").read_text().splitlines()
    assert rows[0].startswith("time,gpu_util") and len(rows) >= 3 and all("424242" in r for r in rows[1:])
