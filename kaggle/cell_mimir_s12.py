from pathlib import Path
import subprocess
import sys
import tempfile


# MimirDraft, phiên 12: kịch bản 9 (P178-P189). Selection giữa 5 chính sách và reference rule, 300 câu holdout, Qwen 1.5B -> 7B.
# 10 cấu hình trong một phiên: 6 với kho thường, 4 với thêm 4 nguồn vô ích. Khoảng 7 giờ. Phiên này thay phiên 11.
# GPU T4 x2, Internet On, KHÔNG cần token, KHÔNG cần gắn dataset. Nên chạy bằng Save Version (Save & Run All).
RESUME = None  # Phiên trước hết giờ: gắn output của phiên đó làm input rồi điền thư mục của nó ở đây, ví dụ "/kaggle/input/ten-output".
HOURS = 11.3
URL = "https://github.com/HoangMaizzz/speculative-world-model.git"
REF = "1c5269f95384d4033f647b2475a7e5327f048281"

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
run(sys.executable, "-u", "scripts/kaggle_mimir.py", "--revision", revision, "--session", "12", "--hours", str(HOURS), *resume_args)
# Xong thì tải về một file: /kaggle/working/mimir_s12/mimir_session12.zip
