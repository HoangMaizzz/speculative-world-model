import os
from pathlib import Path
import subprocess
import sys
import tempfile

# Kiểm tra tính tổng quát (docs/MEMORY_E2E_PREDICTIONS.vi.md, P9–P18). GPU T4 x2, Internet On.
# Notebook "chạy ngay": STAGES = "B,C" (Qwen code rồi related_mem, ~8–8,5 giờ, không cần token)
# Notebook "tự theo dõi": STAGES = "A" (chờ đến khi token đọc được meta-llama rồi chạy Llama, ~4 giờ)
STAGES = "B,C"
INPUT = Path("/kaggle/input/datasets/ainzkhail/e2e-60")  # cùng dataset với các run trước
RESUME = None  # Phiên trước hết giờ: gắn output của phiên đó làm input rồi điền thư mục của nó ở đây.
HOURS = 11
MAX_WAIT_HOURS = 3  # nhóm A: chờ quyền Llama tối đa bấy nhiêu giờ (GPU chờ vẫn tốn quota Kaggle)
URL = "https://github.com/HoangMaizzz/speculative-world-model.git"
REF = "refs/heads/claude/memory-scaling"  # thay bằng commit SHA đầy đủ để mọi phiên dùng cùng code

if not INPUT.is_dir():
    raise FileNotFoundError(f"Kaggle chưa mount dataset: {INPUT}")
if RESUME and not Path(RESUME).is_dir():
    raise FileNotFoundError(RESUME)
if any(s in STAGES for s in ("A", "llama")):
    try:
        from kaggle_secrets import UserSecretsClient
        os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")  # không in ra
    except Exception as error:  # chưa gắn secret: vẫn chạy nhóm B, bỏ qua Llama
        print("Không đọc được Kaggle Secret HF_TOKEN:", type(error).__name__)

scratch = Path("/kaggle/temp")
scratch.mkdir(parents=True, exist_ok=True)
repo = Path(tempfile.mkdtemp(prefix="generality_", dir=scratch))

def run(*args):
    subprocess.run(args, cwd=repo, check=True)

run("git", "init", "-q")
run("git", "fetch", "--depth", "1", URL, REF)
run("git", "checkout", "--detach", "-q", "FETCH_HEAD")
revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
resume_args = ["--resume", str(Path(RESUME).resolve())] if RESUME else []
run(sys.executable, "-u", "scripts/kaggle_pipeline.py", "--revision", revision, "--input", str(INPUT),
    "--stages", STAGES, "--hours", str(HOURS), "--max-wait-hours", str(MAX_WAIT_HOURS), *resume_args)
