from base64 import b64decode
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from zipfile import ZIP_DEFLATED, ZipFile

# Spec-Bench MT-Bench cap 512 (6 arm) + audit FP32 101 chỗ lệch (P82-P86). GPU T4 x2, Internet On. Không cần HF_TOKEN.
# Gắn: dataset chứa specbench_kaggle_input.txt (dataset đã dùng cho lần chạy 19/12).
# Tuỳ chọn: gắn thêm specbench_checkpoint.zip của lần 19/12 để so với cap 256 (không bắt buộc).
# Hết giờ giữa chừng: Save Version, gắn output phiên này làm input phiên sau rồi chạy lại cell (tự tiếp tục).
URL = "https://github.com/HoangMaizzz/speculative-world-model.git"
REF = "e20d29b26e385536cb4af47cdd62327dd48b94ca"
BUDGET_HOURS = 10.5
SESSION_START = time.time()
WORK, INPUT = Path("/kaggle/working"), Path("/kaggle/input")
CACHE = Path("/kaggle/temp/specbench")
CACHE.mkdir(parents=True, exist_ok=True)

# 1. Code của mình ở đúng commit
swm = Path(tempfile.mkdtemp(prefix="swm_", dir="/kaggle/temp"))
for args in (["git", "init", "-q"], ["git", "fetch", "--depth", "1", URL, REF], ["git", "checkout", "--detach", "-q", "FETCH_HEAD"]):
    subprocess.run(args, cwd=swm, check=True)

# 2. Bundle Spec-Bench (kiểm SHA-256 từng file như notebook gốc)
packed = sorted(INPUT.rglob("specbench_kaggle_input.txt")) or sorted(INPUT.rglob("specbench_kaggle_input.zip"))
if len(packed) != 1:
    raise SystemExit(f"Cần gắn đúng một dataset chứa specbench_kaggle_input.txt; thấy {packed}")
packed = packed[0]
payload = BytesIO(b64decode(b"".join(packed.read_bytes().split()), validate=True)) if packed.suffix == ".txt" else packed
with ZipFile(payload) as z:
    mbytes = z.read("bundle_manifest.json")
    manifest = json.loads(mbytes)
    project = CACHE / sha256(mbytes).hexdigest()[:16]
    for name, expected in manifest["hashes"].items():
        data = z.read(name)
        if sha256(data).hexdigest() != expected:
            raise ValueError(f"Hash mismatch: {name}")
        target = project / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
(project / "bundle_manifest.json").write_bytes(mbytes)
for name in ("run_specbench.py", "schedule_cap512.csv", "cap_summary.py", "fp32_summary.py"):
    (project / name).write_bytes((swm / "specbench" / name).read_bytes())   # runner có --limit/--arms/--schedule
repo = project / "repo"

# 3. Môi trường giống lần 19/12
env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
env.update(HF_HOME="/kaggle/temp/specbench_hf", TOKENIZERS_PARALLELISM="false", HF_HUB_DISABLE_TELEMETRY="1",
           OMP_NUM_THREADS="2", PYTHONUNBUFFERED="1")
sys.path[:0] = [str(project), str(repo / "scripts")]
from kaggle_single_cell import ensure_environment, setup_command
log = WORK / "specbench_setup.log"
venv = CACHE / "venv"
python = str(ensure_environment(venv, log))
stamp = venv / "specbench-installed-revision"
if not stamp.is_file() or stamp.read_text() != manifest["revision"]:
    setup_command([python, "-m", "pip", "install", "torch==2.9.0", "--index-url", "https://download.pytorch.org/whl/cu126"], log)
    setup_command([python, "-m", "pip", "install", "-r", str(repo / "requirements-kaggle.txt"),
                   "nanobind==2.9.2", "cmake==3.31.6", "ninja==1.11.1.4", "threadpoolctl"], log)
    setup_command([python, "-m", "pip", "install", "--no-deps", "-e", str(repo)], log)
    stamp.write_text(manifest["revision"])
env["PATH"] = str(Path(python).parent) + os.pathsep + env.get("PATH", "")

# 4. GPU: MT-Bench cap 512, 6 arm (tự tiếp tục nếu đã gắn checkpoint cap 512 của phiên trước)
out = WORK / "specbench_cap512"
ckpt_name = "specbench_cap512_checkpoint.zip"
prior = sorted(INPUT.rglob(ckpt_name))
cmd = [python, "-B", "-u", str(project / "run_specbench.py"), "--output", str(out), "--limit", "512",
       "--arms", "AR,TR,PLD,SD,A11,A01", "--schedule", str(project / "schedule_cap512.csv"), "--skip-pilot",
       "--skip-crosscheck", "--protocol-suffix", "-cap512", "--checkpoint-name", ckpt_name,
       "--deadline", str(SESSION_START + BUDGET_HOURS * 3600 - 1.2 * 3600)]   # chừa ~1,2 giờ cho audit FP32
if prior:
    cmd += ["--resume", str(prior[-1])]
code = subprocess.run(cmd, cwd=repo, env=env).returncode
if code not in (0, 3):
    raise RuntimeError(f"GPU process exited with {code}; checkpoint: {WORK / ckpt_name}")

# 5. Audit FP32 (tự tiếp tục từ file jsonl nếu có)
fp32 = WORK / "specbench_fp32.jsonl"
old_fp32 = sorted(INPUT.rglob("specbench_fp32.jsonl"))
if old_fp32 and not fp32.exists():
    fp32.write_bytes(old_fp32[-1].read_bytes())
subprocess.run([python, "-u", str(swm / "scripts/divergence_fp32.py"), "--cases", str(swm / "experiments/specbench/fp32_cases.json"),
                "--out", str(fp32), "--families", "qwen"], cwd=swm, env=env, check=True)

# 6. Tổng hợp và đóng gói
cap256 = sorted(INPUT.rglob("specbench_checkpoint.zip"))
summ = [python, str(project / "cap_summary.py"), "--checkpoint", str(WORK / ckpt_name), "--out", str(WORK / "specbench_cap512_summary.json")]
if cap256:
    summ += ["--cap256", str(cap256[-1])]
n_rows = sum(n.startswith("rows/") for n in ZipFile(WORK / ckpt_name).namelist())
if n_rows == 160:
    subprocess.run(summ, env=env, check=True)
else:
    print(f"Mới có {n_rows}/160 hàng. Save Version rồi gắn output này để chạy tiếp.")
subprocess.run([python, str(project / "fp32_summary.py"), "--cases", str(swm / "experiments/specbench/fp32_cases.json"),
                "--rows", str(fp32), "--out", str(WORK / "specbench_fp32_summary.json")], env=env, check=True)
with ZipFile(WORK / "specbench_cap512_results.zip", "w", ZIP_DEFLATED) as zf:
    for name in (ckpt_name, "specbench_fp32.jsonl", "specbench_cap512_summary.json", "specbench_fp32_summary.json"):
        if (WORK / name).exists():
            zf.write(WORK / name, name)
print("Xong. Tải về: /kaggle/working/specbench_cap512_results.zip", f"({(time.time() - SESSION_START) / 3600:.1f} giờ)")
