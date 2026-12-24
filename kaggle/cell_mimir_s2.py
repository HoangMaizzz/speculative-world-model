import os
from pathlib import Path
import subprocess
import sys
import tempfile


# MimirDraft, phiên 2 (P111, P117-P125): test 1 trên code (10 cấu hình), test 3 đổi miền (3 cấu hình), test 1 trên Llama (10 cấu hình).
# GPU T4 x2, Internet On, KHÔNG cần gắn dataset. CẦN Kaggle Secret HF_TOKEN (bật cho notebook này) để tải Llama.
# Ước tính khoảng 7,5 giờ, nên chạy bằng Save Version (Save & Run All).
RESUME = None  # Phiên trước hết giờ: gắn output của phiên đó làm input rồi điền thư mục của nó ở đây, ví dụ "/kaggle/input/ten-output".
HOURS = 11.3
URL = "https://github.com/HoangMaizzz/speculative-world-model.git"
REF = "432a1e0a8487abf306fabd16d47fe6bb01ae696c"

if RESUME and not Path(RESUME).is_dir():
    raise FileNotFoundError(RESUME)
try:
    from kaggle_secrets import UserSecretsClient
    os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")  # không in ra
except Exception as error:
    raise SystemExit(f"Cần Kaggle Secret HF_TOKEN để tải Llama ({type(error).__name__})")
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
run(sys.executable, "-u", "scripts/kaggle_mimir.py", "--revision", revision, "--session", "2", "--hours", str(HOURS), *resume_args)
# Xong thì tải về một file: /kaggle/working/mimir_s2/mimir_session2.zip
