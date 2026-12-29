import os
from pathlib import Path
import subprocess
import sys
import tempfile


# MimirDraft, phiên 14 (P198-P215): kịch bản 11 gói A (Qwen, 300 câu holdout, 10 cấu hình), rồi kịch bản 10 phần B (Llama, 200 câu toán, 9 cấu hình).
# GPU T4 x2, Internet On, CẦN Kaggle Secret HF_TOKEN (tài khoản Hugging Face đã được cấp quyền Llama 3.1 và 3.2), KHÔNG cần gắn dataset.
# Khoảng 9-10 giờ. Chạy bằng Save Version (Save & Run All).
RESUME = None  # Phiên trước hết giờ: gắn output của phiên đó làm input rồi điền thư mục của nó ở đây, ví dụ "/kaggle/input/ten-output".
HOURS = 11.3
URL = "https://github.com/HoangMaizzz/speculative-world-model.git"
REF = "fc56d606877da813811456afb197c9a2f74c7c5d"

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
run(sys.executable, "-u", "scripts/kaggle_mimir.py", "--revision", revision, "--session", "14", "--hours", str(HOURS), *resume_args)
# Xong thì tải về một file: /kaggle/working/mimir_s14/mimir_session14.zip
