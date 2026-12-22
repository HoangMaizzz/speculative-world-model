import os
from pathlib import Path
import subprocess
import sys
import tempfile


# Nhóm M5: Mở rộng 1 (P87-P90). GPU T4 x2, Internet On. Chỉ cần seed data; không cần HF_TOKEN.
# m5: suite m5_qwen (target, fixed2_stop, fixed2_fcost, mỗi cái có/không bộ nhớ), 200 câu, khoảng 2,5 giờ.
# m5_replay: chạy lại phiên đó không cần P (chỉ Q), hai loại văn bản, khoảng 1 giờ.
STAGES = "M5"
INPUT = Path("/kaggle/input")      # chứa retrieval_alignment_kaggle_input.zip (tìm tự động theo nội dung)
RESUME = None  # Phiên trước hết giờ: gắn output của phiên đó làm input rồi điền thư mục của nó ở đây.
HOURS = 11.3
URL = "https://github.com/HoangMaizzz/speculative-world-model.git"
REF = "bac5a1f21f7de97d5b4d16f0adc2f194e64b2057"

if RESUME and not Path(RESUME).is_dir():
    raise FileNotFoundError(RESUME)

scratch = Path("/kaggle/temp")
scratch.mkdir(parents=True, exist_ok=True)
repo = Path(tempfile.mkdtemp(prefix="m5_", dir=scratch))

def run(*args):
    subprocess.run(args, cwd=repo, check=True)

run("git", "init", "-q")
run("git", "fetch", "--depth", "1", URL, REF)
run("git", "checkout", "--detach", "-q", "FETCH_HEAD")
revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
resume_args = ["--resume", str(Path(RESUME).resolve())] if RESUME else []
run(sys.executable, "-u", "scripts/kaggle_pipeline.py", "--revision", revision, "--input", str(INPUT),
    "--stages", STAGES, "--hours", str(HOURS), *resume_args)
