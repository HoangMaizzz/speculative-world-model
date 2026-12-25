import os
from pathlib import Path
import subprocess
import sys
import tempfile


# MimirDraft, phiên 4 (P136-P140): 240 câu còn lại của Spec-Bench, sáu nhóm, 6 cấu hình. Qwen 1.5B -> 7B.
# GPU T4 x2, Internet On. KHÔNG cần gắn dataset nào, KHÔNG cần HF_TOKEN. Ước tính khoảng 3,5 giờ, nên chạy bằng Save Version (Save & Run All).
RESUME = None  # Phiên trước hết giờ: gắn output của phiên đó làm input rồi điền thư mục của nó ở đây, ví dụ "/kaggle/input/ten-output".
HOURS = 11.3
URL = "https://github.com/HoangMaizzz/speculative-world-model.git"
REF = "730800fa86679b05083261434d5f187dbd68eb86"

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
run(sys.executable, "-u", "scripts/kaggle_mimir.py", "--revision", revision, "--session", "4", "--hours", str(HOURS), *resume_args)
# Xong thì tải về một file: /kaggle/working/mimir_s4/mimir_session4.zip
