from pathlib import Path
import subprocess
import sys
import tempfile


# MimirDraft, phiên 20 (P319-P326): kịch bản 13, gói D: Spec-Bench 480 câu, target, Token Recycling và năm cấu hình có 32 nút ở target. Qwen.
# GPU T4 x2, Internet On, KHÔNG cần token, KHÔNG cần gắn dataset.
# Khoảng 7,5 giờ. Chạy bằng Save Version (Save & Run All).
RESUME = None  # Phiên trước hết giờ: gắn output của phiên đó làm input rồi điền thư mục của nó ở đây, ví dụ "/kaggle/input/ten-output".
HOURS = 11.3
URL = "https://github.com/HoangMaizzz/speculative-world-model.git"
REF = "79c78db03493bfb2d7a4d004f9e93818c2be59c4"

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
run(sys.executable, "-u", "scripts/kaggle_mimir.py", "--revision", revision, "--session", "20", "--hours", str(HOURS), *resume_args)
# Xong thì tải về một file: /kaggle/working/mimir_s20/mimir_session20.zip
