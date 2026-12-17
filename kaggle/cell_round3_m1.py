import os
from pathlib import Path
import subprocess
import sys
import tempfile

# Vòng 3, notebook M1 (docs/MEMORY_E2E_PREDICTIONS.vi.md, P58-P64). GPU T4 x2, Internet On.
# table_qwen: bảng chính Qwen toán một phiên (mọi baseline + method + bộ nhớ + xếp hạng tự hiệu chỉnh), rồi loo_qwen:
# bỏ từng nguồn bộ nhớ. Chạy song song được với notebook M2. Chỉ cần seed data; không cần HF_TOKEN.
STAGES = "M1"
INPUT = Path("/kaggle/input")      # chứa retrieval_alignment_kaggle_input.zip (tìm tự động theo nội dung)
BUNDLES = Path("/kaggle/input")
RESUME = None  # Phiên trước hết giờ: gắn output của phiên đó làm input rồi điền thư mục của nó ở đây.
HOURS = 11.3
URL = "https://github.com/HoangMaizzz/speculative-world-model.git"
REF = "416cc0cf35c436a2c6f2e145aca43a15e3bdc6c7"

if RESUME and not Path(RESUME).is_dir():
    raise FileNotFoundError(RESUME)

scratch = Path("/kaggle/temp")
scratch.mkdir(parents=True, exist_ok=True)
repo = Path(tempfile.mkdtemp(prefix="round3_", dir=scratch))

def run(*args):
    subprocess.run(args, cwd=repo, check=True)

run("git", "init", "-q")
run("git", "fetch", "--depth", "1", URL, REF)
run("git", "checkout", "--detach", "-q", "FETCH_HEAD")
revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
resume_args = ["--resume", str(Path(RESUME).resolve())] if RESUME else []
run(sys.executable, "-u", "scripts/kaggle_pipeline.py", "--revision", revision, "--input", str(INPUT),
    "--stages", STAGES, "--hours", str(HOURS), "--bundles", str(BUNDLES), *resume_args)
