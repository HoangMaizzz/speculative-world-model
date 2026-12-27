import os
from pathlib import Path
import subprocess
import sys
import tempfile


# MimirDraft, phiên 9 và 10 (kịch bản 6, P152-P158): thêm bản cố định tinh chỉnh, MimirDraft thêm điểm cố định và luật dừng theo token.
# Tạo 2 notebook, dán cùng cell này, chỉ đổi SESSION:
#   9 = Qwen, 300 câu holdout (khoảng 9 giờ, chạy trước)      10 = Llama toán + EAGLE-3 (khoảng 6 giờ, CẦN Kaggle Secret HF_TOKEN)
# GPU T4 x2, Internet On, KHÔNG cần gắn dataset. Nên chạy bằng Save Version (Save & Run All).
SESSION = 9
RESUME = None  # Phiên trước hết giờ: gắn output của phiên đó làm input rồi điền thư mục của nó ở đây, ví dụ "/kaggle/input/ten-output".
HOURS = 11.3
URL = "https://github.com/HoangMaizzz/speculative-world-model.git"
REF = "7082c63b63b85dd2137173bf9fc47b536c10cc9c"

if SESSION not in (9, 10):
    raise ValueError("SESSION phải là 9 hoặc 10")
if RESUME and not Path(RESUME).is_dir():
    raise FileNotFoundError(RESUME)
if SESSION == 10:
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
run(sys.executable, "-u", "scripts/kaggle_mimir.py", "--revision", revision, "--session", str(SESSION), "--hours", str(HOURS), *resume_args)
# Xong thì tải về một file: /kaggle/working/mimir_s9/mimir_session9.zip (hoặc mimir_s10/mimir_session10.zip)
