from pathlib import Path
import subprocess
import sys
import tempfile

RESUME = None   # Điền đường dẫn memory_corpus.zip của lần chạy trước để chạy tiếp.
HOURS = 9       # ước tính 1–3 giờ cho ~3.470 prompt (1.500 GSM8K + 1.500 MATH + ~470 MBPP), batch 24
BATCH = 24      # tự giảm một nửa nếu hết bộ nhớ GPU
SMOKE = False   # True: 4 + 4 + 4 prompt × 64 token để kiểm tra môi trường trước
NO_MBPP = False # True: chỉ chạy G1 (bỏ G1b)
URL = "https://github.com/HoangMaizzz/speculative-world-model.git"
REF = "refs/heads/claude/memory-scaling"  # đổi nếu bạn push dưới tên khác

checkpoint = Path(RESUME).resolve() if RESUME else None
if checkpoint is not None and not checkpoint.is_file():
    raise FileNotFoundError(checkpoint)

scratch = Path("/kaggle/temp")
scratch.mkdir(parents=True, exist_ok=True)
repo = Path(tempfile.mkdtemp(prefix="memory_corpus_", dir=scratch))

def run(*args, cwd=repo):
    subprocess.run(args, cwd=cwd, check=True)

run("git", "init", "-q")
run("git", "fetch", "--depth", "1", URL, REF)
run("git", "checkout", "--detach", "-q", "FETCH_HEAD")
revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
extra = (["--resume", str(checkpoint)] if checkpoint else []) + (["--smoke"] if SMOKE else []) \
    + (["--no-mbpp"] if NO_MBPP else [])
run(
    sys.executable, "-u", "kaggle_memory_corpus.py", "--revision", revision,
    "--hours", str(HOURS), "--batch", str(BATCH), *extra,
    cwd=repo/"scripts",
)
