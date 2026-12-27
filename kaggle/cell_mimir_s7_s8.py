import os
from pathlib import Path
import subprocess
import sys
import tempfile


# MimirDraft, phiên 7 và 8 (P145, P147-P151): bản cuối (MimirDraft 64) so với các baseline công khai, mỗi thiết lập một phiên.
# Tạo 2 notebook, dán cùng cell này, chỉ đổi SESSION:
#   8 = Qwen, 300 câu holdout (khoảng 8 giờ)      7 = Llama toán + EAGLE-3 (khoảng 6 giờ, CẦN Kaggle Secret HF_TOKEN)
# GPU T4 x2, Internet On, KHÔNG cần gắn dataset. Nên chạy bằng Save Version (Save & Run All).
SESSION = 8
RESUME = None  # Phiên trước hết giờ: gắn output của phiên đó làm input rồi điền thư mục của nó ở đây, ví dụ "/kaggle/input/ten-output".
HOURS = 11.3
URL = "https://github.com/HoangMaizzz/speculative-world-model.git"
REF = "e3eb5dee7f588da41d4e8deef35561f8797978d9"

if SESSION not in (7, 8):
    raise ValueError("SESSION phải là 7 hoặc 8")
if RESUME and not Path(RESUME).is_dir():
    raise FileNotFoundError(RESUME)
if SESSION == 7:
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
# Xong thì tải về một file: /kaggle/working/mimir_s8/mimir_session8.zip (hoặc mimir_s7/mimir_session7.zip)
