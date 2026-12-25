import os
from pathlib import Path
import subprocess
import sys
import tempfile


# MimirDraft, phiên 3 (P112, P113, P127-P131): test 6 trên 300 câu mới (7 cấu hình) rồi test 5 Spec-Bench, sáu nhóm (6 cấu hình). Qwen 1.5B -> 7B.
# GPU T4 x2, Internet On. KHÔNG cần gắn dataset nào, KHÔNG cần HF_TOKEN. Ước tính khoảng 8 giờ, nên chạy bằng Save Version (Save & Run All).
RESUME = None  # Phiên trước hết giờ: gắn output của phiên đó làm input rồi điền thư mục của nó ở đây, ví dụ "/kaggle/input/ten-output".
HOURS = 11.3
URL = "https://github.com/HoangMaizzz/speculative-world-model.git"
REF = "158bd54e5bd4da2d6f588f883763d51abfa2afaf"

if RESUME and not Path(RESUME).is_dir():
    raise FileNotFoundError(RESUME)
scratch = Path("/kaggle/temp")
scratch.mkdir(parents=True, exist_ok=True)
repo = Path(tempfile.mkdtemp(prefix="mimir_", dir=scratch))

def run(*args):
    subprocess.run(args, cwd=repo, check=True)

run("git", "init", "-q")
run("git", "fetch", "--depth", "1", URL, REF)
run("git", "checkout", "--detach", "-q", "FETCH_HEAD")
revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
resume_args = ["--resume", str(Path(RESUME).resolve())] if RESUME else []
run(sys.executable, "-u", "scripts/kaggle_mimir.py", "--revision", revision, "--session", "3", "--hours", str(HOURS), *resume_args)
# Xong thì tải về một file: /kaggle/working/mimir_s3/mimir_session3.zip
