from hashlib import sha256
from pathlib import Path
import subprocess
import sys
import tempfile

INPUT = Path("/kaggle/input/datasets/ainzkhail/e2e-60")
URL = "https://github.com/HoangMaizzz/speculative-world-model.git"
REV = "<COMMIT_SHA>"  # SHA 40 ký tự của commit đã push
DATA_SHA = "5c8835603b8242166c1549d72fd5850c181feb9e391abe3bee189147150a16b4"
RESUME = None  # Lần chạy tiếp: đường dẫn full_eval_results.zip của lần chạy related trước (thêm vào notebook làm input)
HOURS = 11.0   # Tạm dừng an toàn trước giới hạn 12 giờ của Kaggle

if not INPUT.is_dir():
    raise FileNotFoundError(f"Kaggle chưa mount dataset: {INPUT}")
data = next(
    (p for p in sorted(INPUT.rglob("retrieval_alignment_data.json"))
     if sha256(p.read_bytes()).hexdigest() == DATA_SHA),
    None,
)
if data is None:
    raise FileNotFoundError(f"Không tìm thấy retrieval_alignment_data.json đúng phiên bản trong {INPUT}")
if RESUME and not Path(RESUME).is_file():
    raise FileNotFoundError(RESUME)

temp = Path("/kaggle/temp")
temp.mkdir(parents=True, exist_ok=True)
repo = Path(tempfile.mkdtemp(prefix="full_eval_related200_", dir=temp))
def run(*args):
    subprocess.run(args, cwd=repo, check=True)

run("git", "init", "-q")
run("git", "fetch", "--depth", "1", URL, REV)
run("git", "checkout", "--detach", "-q", REV)
# Bộ bài liên quan: 10 cấu hình x 200 câu mới, ước tính khoảng 6-7 giờ trên T4 x2.
cmd = [sys.executable, "-u", "scripts/kaggle_full_eval.py",
       "--input", str(data), "--revision", REV, "--suite", "related", "--max-new", "256", "--hours", str(HOURS)]
if RESUME:
    cmd += ["--resume", str(RESUME)]
run(*cmd)
