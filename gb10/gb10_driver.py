"""GB10 (DGX Spark) driver: runs inside the swm-gb10 container (see README_GB10.md), resumable, one stage at a time.

Phases
  check  environment check (GPU, torch, CUDA arch, Hugging Face access); no model run
  calib  calibration: first 20 planned prompts of table_qwen, eagle_ref and EAGLE-3, then gb10_forecast.json (P45, P46,
         P56). Stop here and send the forecast back: it is committed to git before the E2E phase (pre-registration).
  e2e    table_qwen (11 arms, 200 prompts), eagle_ref (Llama, 3 arms), EAGLE-3 (naive / default tree / + memory),
         EAGLE-3 tree sweep (auxiliary). Scores P43-P47 and P55-P57 offline.
  extra  optional: table_llama and table_code (main tables of the other two settings on GB10)
  m5     Extension 1 on GB10 (P97-P99): m5_llama (target, adaptive and fixed-cost stop rule, each with/without memory,
         200 prompts), then its P-free replay. Compared offline with the same suite on Kaggle T4.
  status stage-by-stage state
Every stage resumes where it stopped: run the same phase again after an interruption."""
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import threading
import sys
import time
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(os.environ.get("SWM_ROOT", "/work"))
REPO = ROOT/"repo"
INPUTS = ROOT/"inputs"
RESULTS = Path(os.environ.get("SWM_RESULTS", ROOT/"results"))
SWM_PY = os.environ.get("SWM_PY", "/opt/swm/bin/python")
EAGLE_PY = os.environ.get("EAGLE_PY", "/opt/eagle/bin/python")
EAGLE_SRC = os.environ.get("EAGLE_SRC", "/opt/eagle-src")
CALIB_PROMPTS = int(os.environ.get("SWM_CALIB_PROMPTS", "20"))
SEEDS = INPUTS/"retrieval_alignment_kaggle_input.zip"
LLAMA_BUNDLE = INPUTS/"memory_corpus_llama.zip"
CODE_BUNDLE = INPUTS/"memory_corpus_code.zip"
T4 = REPO/"experiments/gb10/t4_reference"
ARCHIVE = "full_eval_results.zip"

# name -> (kind, suite or script, bundle, prompt limit, prompts-from stage)
STAGES = {
    "calib_table_qwen": ("full_eval", "table_qwen", None, CALIB_PROMPTS, None),
    "calib_eagle_ref": ("full_eval", "eagle_ref", LLAMA_BUNDLE, CALIB_PROMPTS, None),
    "calib_eagle3": ("eagle", "eagle3_t4.py", LLAMA_BUNDLE, CALIB_PROMPTS, "calib_eagle_ref"),
    "forecast": ("forecast", None, None, None, None),
    "table_qwen": ("full_eval", "table_qwen", None, None, None),
    "eagle_ref": ("full_eval", "eagle_ref", LLAMA_BUNDLE, None, None),
    "eagle3": ("eagle", "eagle3_t4.py", LLAMA_BUNDLE, None, "eagle_ref"),
    "eagle_tune": ("eagle", "eagle3_tune.py", None, None, "eagle_ref"),
    "table_llama": ("full_eval", "table_llama", LLAMA_BUNDLE, None, None),
    "table_code": ("full_eval", "table_code", CODE_BUNDLE, None, None),
    "m5_llama": ("full_eval", "m5_llama", LLAMA_BUNDLE, None, None),
    "m5_llama_replay": ("replay", "m5_llama", LLAMA_BUNDLE, None, "m5_llama"),
}
PHASES = {"calib": ["calib_table_qwen", "calib_eagle_ref", "calib_eagle3", "forecast"],
          "e2e": ["table_qwen", "eagle_ref", "eagle3", "eagle_tune"],
          "extra": ["table_llama", "table_code"],
          "m5": ["m5_llama", "m5_llama_replay"]}


def revision():
    return (REPO/"REVISION.txt").read_text().strip()


MONITOR_S = float(os.environ.get("SWM_MONITOR_S", "30"))
WAIT_IDLE = os.environ.get("SWM_WAIT_IDLE", "0") == "1"


def _tree(root):
    """PIDs of root and all its descendants, from /proc (Linux)."""
    parent = {}
    for d in Path("/proc").iterdir():
        if d.name.isdigit():
            try:
                parent[int(d.name)] = int((d/"stat").read_text().rsplit(")", 1)[1].split()[1])
            except (OSError, IndexError, ValueError):
                pass
    pids, grew = {root}, True
    while grew:
        new = {pid for pid, pp in parent.items() if pp in pids} - pids
        pids |= new
        grew = bool(new)
    return pids


def gpu_snapshot(own=frozenset()):
    """GPU utilisation, memory and the compute processes on the GPU that are not ours (another job sharing the GB10)."""
    snap = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), load1=round(os.getloadavg()[0], 2), cpus=os.cpu_count())
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=20).stdout.strip().splitlines()
        snap["gpu_util"], snap["gpu_mem_mib"] = [x.strip() for x in (q[0].split(",") + ["", ""])[:2]] if q else ("", "")
        apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                               "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20).stdout
        foreign = []
        for line in apps.strip().splitlines():
            parts = [x.strip() for x in line.split(",")]
            if parts and parts[0].isdigit() and int(parts[0]) not in own:
                foreign.append(":".join(parts))
        snap["foreign_gpu_procs"] = ";".join(foreign)
    except (OSError, subprocess.SubprocessError) as e:
        snap["gpu_util"], snap["gpu_mem_mib"], snap["foreign_gpu_procs"] = "", "", f"nvidia-smi failed: {type(e).__name__}"
    return snap


class Monitor(threading.Thread):
    """Logs a GPU/CPU snapshot every MONITOR_S seconds to <stage>/monitor.csv while a stage runs, so a parallel job on
    the server shows up in the results (its windows can then be reported or left out of the timing)."""
    FIELDS = ("time", "gpu_util", "gpu_mem_mib", "load1", "cpus", "foreign_gpu_procs")

    def __init__(self, path, root_pid):
        super().__init__(daemon=True)
        self.path, self.root, self.stop = path, root_pid, threading.Event()

    def run(self):
        new = not self.path.exists()
        with self.path.open("a", newline="") as f:
            w = csv.DictWriter(f, self.FIELDS)
            if new:
                w.writeheader()
            while not self.stop.is_set():
                w.writerow(gpu_snapshot(_tree(self.root)))
                f.flush()
                self.stop.wait(MONITOR_S)


def wait_until_idle(name):
    """Warn (or, with SWM_WAIT_IDLE=1, wait) while another process is using the GPU."""
    while True:
        snap = gpu_snapshot(_tree(os.getpid()))
        if not snap["foreign_gpu_procs"] or snap["foreign_gpu_procs"].startswith("nvidia-smi failed"):
            return
        print(f"[{name}] WARNING: another process is using the GPU ({snap['foreign_gpu_procs']}, GPU {snap['gpu_util']}%, "
              f"load {snap['load1']}). Timings will be slower and noisier."
              + (" Waiting (SWM_WAIT_IDLE=1)..." if WAIT_IDLE else " Set SWM_WAIT_IDLE=1 to wait for it to finish."),
              flush=True)
        if not WAIT_IDLE:
            return
        time.sleep(120)


def env_for(limit=None):
    env = dict(os.environ)
    env.update(SWM_DEVICE="gb10", PYTHONPATH=f"{REPO/'src'}:{REPO/'scripts'}", OMP_NUM_THREADS="2",
               TOKENIZERS_PARALLELISM="false", HF_HUB_DISABLE_TELEMETRY="1", PYTHONUNBUFFERED="1")
    env.setdefault("HF_HOME", "/hf")
    env.pop("SWM_PROMPT_LIMIT", None)
    if limit:
        env["SWM_PROMPT_LIMIT"] = str(limit)
    return env


def done(name):
    kind = STAGES[name][0]
    out = RESULTS/name
    try:
        if kind == "full_eval":
            return bool(json.loads((out/"summary.json").read_text()).get("finished"))
        if kind == "replay":
            return bool(json.loads((out/"replay.json").read_text()).get("finished"))
        if kind == "eagle":
            result = "eagle3_results.json" if STAGES[name][1] == "eagle3_t4.py" else "eagle_tune_results.json"
            return bool(json.loads((out/result).read_text()).get("finished"))
        return (RESULTS/"gb10_forecast.json").is_file()
    except (OSError, ValueError):
        return False


def command(name):
    kind, target, bundle, limit, source = STAGES[name]
    out = RESULTS/name
    if kind == "full_eval":
        cmd = [SWM_PY, "-u", str(REPO/"scripts/benchmark_full_eval.py"), "--input", str(SEEDS), "--output", str(out),
               "--revision", revision(), "--suite", target, "--max-new", "256", "--hours", "1000"]
        if bundle:
            cmd += ["--bundle", str(bundle)]
        if (out/ARCHIVE).is_file():
            cmd += ["--resume", str(out/ARCHIVE)]
        return cmd, env_for(limit)
    if kind == "replay":       # Q only: every verification answered from the session's output text
        cmd = [SWM_PY, "-u", str(REPO/"scripts/benchmark_full_eval.py"), "--input", str(SEEDS), "--output", str(out),
               "--revision", revision(), "--suite", target, "--max-new", "256", "--hours", "1000",
               "--bundle", str(bundle), "--replay-of", str(RESULTS/source/ARCHIVE)]
        return cmd, env_for()
    if kind == "eagle":
        cmd = [EAGLE_PY, "-u", str(REPO/"scripts"/target), "--eagle-src", EAGLE_SRC, "--prompts",
               str(RESULTS/source/ARCHIVE), "--output", str(out), "--revision", revision(), "--hours", "1000"]
        if bundle:
            cmd += ["--bundle", str(bundle)]
        if limit:
            cmd += ["--limit", str(limit)]
        return cmd, env_for()
    cmd = [SWM_PY, "-u", str(REPO/"scripts/gb10_forecast.py"), "--t4-table", str(T4/"table_qwen_t4.zip"),
           "--t4-eagle-ref", str(T4/"eagle_ref_t4.zip"), "--calib-table", str(RESULTS/"calib_table_qwen"),
           "--calib-eagle-ref", str(RESULTS/"calib_eagle_ref"), "--calib-eagle3", str(RESULTS/"calib_eagle3"),
           "--out", str(RESULTS/"gb10_forecast.json")]
    return cmd, env_for()


def run_stage(name, dry=False):
    if done(name):
        print(f"[{name}] done", flush=True)
        return 0
    cmd, env = command(name)
    out = RESULTS/name
    print(f"[{name}] {' '.join(cmd)}", flush=True)
    if dry:
        return 0
    out.mkdir(parents=True, exist_ok=True)
    wait_until_idle(name)
    start = time.time()
    with (out/"driver.log").open("a") as log:
        log.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(cmd)}\n")
        proc = subprocess.Popen(cmd, cwd=REPO, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                bufsize=1)
        monitor = Monitor(out/"monitor.csv", proc.pid)
        monitor.start()
        for line in proc.stdout:
            sys.stdout.write(line)
            log.write(line)
        code = proc.wait()
        monitor.stop.set()
        monitor.join(timeout=60)
    print(f"[{name}] exit {code} after {(time.time() - start) / 3600:.2f} h", flush=True)
    return code


def pack(phase):
    target = RESULTS/f"gb10_{phase}_results.zip"
    keep = (ARCHIVE, "manifest.json", "summary.json", "driver.log", "rows.jsonl", "sweep.jsonl", "eagle3_results.json",
            "eagle_tune_results.json", "per_prompt.csv", "monitor.csv", "replay.json", "preflight.json")
    with ZipFile(target, "w", ZIP_DEFLATED) as z:
        for name in PHASES[phase]:
            folder = RESULTS/name
            for f in sorted(folder.glob("*")) if folder.is_dir() else []:
                if f.name in keep:
                    z.write(f, f"{name}/{f.name}")
        for extra in ("gb10_forecast.json", "check_env.json"):
            if (RESULTS/extra).is_file():
                z.write(RESULTS/extra, extra)
    print("Results:", target, f"({target.stat().st_size / 2**20:.1f} MB)", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("phase", choices=("check", "calib", "e2e", "extra", "m5", "status"))
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    if a.phase == "check":
        return subprocess.call([SWM_PY, str(REPO/"gb10/check_env.py"), "--out", str(RESULTS/"check_env.json")],
                               env=env_for())
    if a.phase == "status":
        for phase, names in PHASES.items():
            for name in names:
                print(f"{phase:6s} {name:18s} {'done' if done(name) else 'pending'}")
        return 0
    if a.phase == "e2e" and not done("forecast") and not a.dry_run:
        raise SystemExit("Run the calib phase first and send results/gb10_forecast.json to be committed.")
    for f in (SEEDS, LLAMA_BUNDLE) + ((CODE_BUNDLE,) if a.phase == "extra" else ()):
        if not f.is_file() and not a.dry_run:
            raise SystemExit(f"Missing input {f}")
    for name in PHASES[a.phase]:
        code = run_stage(name, a.dry_run)
        if code:
            raise SystemExit(f"Stage {name} failed with exit {code}; fix the cause and run the same phase again "
                             f"(it resumes). Log: {RESULTS/name/'driver.log'}")
    if not a.dry_run:
        pack(a.phase)
        if a.phase == "calib":
            print("\nCalibration finished. Send results/gb10_forecast.json (and gb10_calib_results.zip) back; "
                  "start `./run_gb10.sh e2e` only after the forecast is committed.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
