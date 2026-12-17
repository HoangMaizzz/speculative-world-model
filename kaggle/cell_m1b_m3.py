import os
from pathlib import Path
import subprocess
import sys
import tempfile


# Notebook M1b + M3 (P61-P62, P65, P67, P68). GPU T4 x2, Internet On. Chỉ cần seed data; không cần HF_TOKEN.
# loo_qwen chạy lại (bản cũ dừng sau câu 1 vì suite không có target_ar; đã sửa), rồi decoy (đối thủ giả trọng số
# 0/nửa/đủ), order1..3 (ba thứ tự request reset), eos (tới 1.024 token). Ước khoảng 7 giờ.
STAGES = "loo_qwen,M3"
INPUT = Path("/kaggle/input")      # chứa retrieval_alignment_kaggle_input.zip (tìm tự động theo nội dung)
BUNDLES = Path("/kaggle/input")
RESUME = None  # Phiên trước hết giờ: gắn output của phiên đó làm input rồi điền thư mục của nó ở đây.
HOURS = 11.3
URL = "https://github.com/HoangMaizzz/speculative-world-model.git"
REF = "d40314c4bf9a02413f857d18d4358272e5bfedca"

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
