import os
from pathlib import Path
import subprocess
import sys
import tempfile

# W2 (mock review 17/12): tính lại 173 chỗ lệch đầu tiên so với target bằng P ở FP32 trên đúng prefix đã khớp.
# GPU T4 x2, Internet On. Không cần dataset. Cần Kaggle Secret HF_TOKEN (Llama). Khoảng 1 giờ (tải 2 model + 173 forward).
URL = "https://github.com/HoangMaizzz/speculative-world-model.git"
REF = "693e6636e0381df3be006fbeaa20df034e46660d"
OUT = Path("/kaggle/working/divergence_fp32.jsonl")   # chạy lại cell này sẽ tiếp tục từ chỗ đã ghi

try:
    from kaggle_secrets import UserSecretsClient
    os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")  # không in ra
except Exception as error:
    raise SystemExit(f"Cần Kaggle Secret HF_TOKEN để tải Llama ({type(error).__name__})")

scratch = Path("/kaggle/temp")
scratch.mkdir(parents=True, exist_ok=True)
repo = Path(tempfile.mkdtemp(prefix="div_", dir=scratch))

def run(*args):
    subprocess.run(args, cwd=repo, check=True)

run("git", "init", "-q")
run("git", "fetch", "--depth", "1", URL, REF)
run("git", "checkout", "--detach", "-q", "FETCH_HEAD")
run(sys.executable, "-u", "scripts/divergence_fp32.py", "--out", str(OUT))
print("Xong:", OUT, sum(1 for _ in OUT.open()), "dòng")
