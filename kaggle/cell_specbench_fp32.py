import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile

# Chỉ chạy lại audit FP32 của Spec-Bench (101 chỗ lệch, P86) sau lần OOM 19/12. GPU T4 x2, Internet On. Không cần HF_TOKEN.
# Tuỳ chọn: gắn output của phiên cap 512 vừa lỗi (nếu có specbench_fp32.jsonl thì tiếp tục từ đó).
# Hết giờ giữa chừng: Save Version, gắn output phiên này rồi chạy lại cell (tự tiếp tục).
URL = "https://github.com/HoangMaizzz/speculative-world-model.git"
REF = "75f898eb9510b5ee390addb8d2072d8eca62008d"
WORK, INPUT = Path("/kaggle/working"), Path("/kaggle/input")
Path("/kaggle/temp").mkdir(parents=True, exist_ok=True)

swm = Path(tempfile.mkdtemp(prefix="swm_", dir="/kaggle/temp"))
for args in (["git", "init", "-q"], ["git", "fetch", "--depth", "1", URL, REF], ["git", "checkout", "--detach", "-q", "FETCH_HEAD"]):
    subprocess.run(args, cwd=swm, check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==4.53.3", "accelerate==1.10.1"], check=True)

fp32 = WORK / "specbench_fp32.jsonl"
old = sorted(INPUT.rglob("specbench_fp32.jsonl"))
if old and not fp32.exists():
    fp32.write_bytes(old[-1].read_bytes())
print("Đã có sẵn", sum(1 for _ in fp32.open()) if fp32.exists() else 0, "/ 101 dòng")

env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
env.update(HF_HOME="/kaggle/temp/hf", HF_HUB_DISABLE_TELEMETRY="1", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
cases = swm / "experiments/specbench/fp32_cases.json"
subprocess.run([sys.executable, "-u", str(swm / "scripts/divergence_fp32.py"), "--cases", str(cases), "--out", str(fp32),
                "--families", "qwen"], cwd=swm, env=env, check=True)
subprocess.run([sys.executable, str(swm / "specbench/fp32_summary.py"), "--cases", str(cases), "--rows", str(fp32),
                "--out", str(WORK / "specbench_fp32_summary.json")], env=env, check=True)
with ZipFile(WORK / "specbench_fp32_results.zip", "w", ZIP_DEFLATED) as zf:
    for name in ("specbench_fp32.jsonl", "specbench_fp32_summary.json"):
        zf.write(WORK / name, name)
print(json.dumps(json.loads((WORK / "specbench_fp32_summary.json").read_text()), indent=1))
print("Xong. Tải về: /kaggle/working/specbench_fp32_results.zip")
