import os
from pathlib import Path
import subprocess
import sys
import tempfile


# MimirDraft, phiên 10 và 11 (P145, P147-P151, P159-P168): thêm bản cố định tinh chỉnh chạy với luật dừng cũ.
# Mỗi phiên một notebook, dán cùng cell này, chỉ đổi SESSION:
#   10 = Llama toán, 17 cấu hình, rồi EAGLE-3 (khoảng 7-8 giờ, CẦN Kaggle Secret HF_TOKEN)
#   11 = Qwen, 300 câu holdout, 6 cấu hình với luật dừng cũ (khoảng 4 giờ, không cần token)
# GPU T4 x2, Internet On, KHÔNG cần gắn dataset. Nên chạy bằng Save Version (Save & Run All).
SESSION = 10
RESUME = None  # Phiên trước hết giờ: gắn output của phiên đó làm input rồi điền thư mục của nó ở đây, ví dụ "/kaggle/input/ten-output".
HOURS = 11.3
URL = "https://github.com/HoangMaizzz/speculative-world-model.git"
REF = "8e9a65c1277b3a441041b446d67a8482e2b1aa70"

if SESSION not in (10, 11):
    raise ValueError("SESSION phải là 10 hoặc 11")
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
# Xong thì tải về một file: /kaggle/working/mimir_s10/mimir_session10.zip (hoặc mimir_s11/mimir_session11.zip)
