import os
from pathlib import Path
import subprocess
import sys
import tempfile


# E3: cùng một nguồn bộ nhớ đặt trong Q, đưa cho P, hoặc cả hai (P100-P105). Qwen 1.5B -> 7B, toán và tóm tắt.
# GPU T4 x2, Internet On. KHÔNG cần gắn dataset nào, KHÔNG cần HF_TOKEN. Ước tính 3-5 giờ.
RESUME = None  # Phiên trước hết giờ: gắn output của phiên đó làm input rồi điền thư mục của nó ở đây.
HOURS = 11.3
URL = "https://github.com/HoangMaizzz/speculative-world-model.git"
REF = "20eb4f820e1c2c9680e46d716ccc72ca5ab362e0"

if RESUME and not Path(RESUME).is_dir():
    raise FileNotFoundError(RESUME)
scratch = Path("/kaggle/temp")
scratch.mkdir(parents=True, exist_ok=True)
repo = Path(tempfile.mkdtemp(prefix="e3_", dir=scratch))

def run(*args):
    subprocess.run(args, cwd=repo, check=True)

run("git", "init", "-q")
run("git", "fetch", "--depth", "1", URL, REF)
run("git", "checkout", "--detach", "-q", "FETCH_HEAD")
revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
resume_args = ["--resume", str(Path(RESUME).resolve())] if RESUME else []
run(sys.executable, "-u", "scripts/kaggle_e3.py", "--revision", revision, "--hours", str(HOURS), *resume_args)
# Xong thì tải về: /kaggle/working/e3/e3_results.zip
