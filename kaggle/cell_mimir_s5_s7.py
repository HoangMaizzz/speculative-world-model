import os
from pathlib import Path
import subprocess
import sys
import tempfile


# MimirDraft, phiên 5-7 (P141-P146): bản cuối (MimirDraft 64) so với các baseline công khai, mỗi thiết lập một phiên.
# Tạo 3 notebook, dán cùng cell này, chỉ đổi SESSION:
#   5 = Qwen toán (khoảng 5,5 giờ)   6 = Qwen code (khoảng 5,5 giờ)   7 = Llama toán + EAGLE-3 (khoảng 6 giờ, CẦN Kaggle Secret HF_TOKEN)
# GPU T4 x2, Internet On, KHÔNG cần gắn dataset. Nên chạy bằng Save Version (Save & Run All).
SESSION = 5
RESUME = None  # Phiên trước hết giờ: gắn output của phiên đó làm input rồi điền thư mục của nó ở đây, ví dụ "/kaggle/input/ten-output".
HOURS = 11.3
URL = "https://github.com/HoangMaizzz/speculative-world-model.git"
REF = "e13f2ab29249b22f699181af68c4cacafeb826e7"

if SESSION not in (5, 6, 7):
    raise ValueError("SESSION phải là 5, 6 hoặc 7")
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
# Xong thì tải về một file: /kaggle/working/mimir_s5/mimir_session5.zip (hoặc s6, s7)
