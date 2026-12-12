from pathlib import Path
import subprocess
import sys
import tempfile

RESUME = None   # Điền đường dẫn longcot_reuse_traces.zip của lần chạy trước để chạy tiếp.
HOURS = 9       # ước tính ~2,5 giờ sinh cho 40 câu × tối đa 4096 token, cộng tải model và cài đặt
MAX_NEW = 4096
SMOKE = False   # True: 2 câu × 256 token để kiểm tra môi trường trước
URL = "https://github.com/HoangMaizzz/speculative-world-model.git"
REF = "refs/heads/claude/longcot-reuse"  # đổi nếu bạn push dưới tên khác

checkpoint = Path(RESUME).resolve() if RESUME else None
if checkpoint is not None and not checkpoint.is_file():
    raise FileNotFoundError(checkpoint)

scratch = Path("/kaggle/temp")
scratch.mkdir(parents=True, exist_ok=True)
repo = Path(tempfile.mkdtemp(prefix="longcot_reuse_", dir=scratch))

def run(*args, cwd=repo):
    subprocess.run(args, cwd=cwd, check=True)

run("git", "init", "-q")
run("git", "fetch", "--depth", "1", URL, REF)
run("git", "checkout", "--detach", "-q", "FETCH_HEAD")
revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
extra = (["--resume", str(checkpoint)] if checkpoint else []) + (["--smoke"] if SMOKE else [])
run(
    sys.executable, "-u", "kaggle_longcot_reuse.py", "--revision", revision,
    "--max-new", str(MAX_NEW), "--hours", str(HOURS), *extra,
    cwd=repo/"scripts",
)
