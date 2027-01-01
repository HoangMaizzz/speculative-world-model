from pathlib import Path
import subprocess
import sys
import tempfile


# MimirDraft, phiên 18 (P279-P301): kịch bản 13, gói A (32 tập con nguồn, P1-P10) rồi gói B (các ô còn thiếu của bảng thêm nguồn, U0-U9). Qwen, 300 câu holdout.
# GPU T4 x2, Internet On, KHÔNG cần token, KHÔNG cần gắn dataset.
# Khoảng 10 giờ. Chạy bằng Save Version (Save & Run All).
RESUME = None  # Phiên trước hết giờ: gắn output của phiên đó làm input rồi điền thư mục của nó ở đây, ví dụ "/kaggle/input/ten-output".
HOURS = 11.3
URL = "https://github.com/HoangMaizzz/speculative-world-model.git"
REF = "c4452da2d2dccc354731c34e46d5d898305e0c0d"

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
run(sys.executable, "-u", "scripts/kaggle_mimir.py", "--revision", revision, "--session", "18", "--hours", str(HOURS), *resume_args)
# Xong thì tải về một file: /kaggle/working/mimir_s18/mimir_session18.zip
