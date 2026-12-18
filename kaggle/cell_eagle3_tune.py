import os
from pathlib import Path
import subprocess
import sys
import tempfile

# W5(iii): EAGLE-3 với cây tinh chỉnh cho T4 (docs/MEMORY_E2E_PREDICTIONS.vi.md, P76-P80). GPU T4 x2, Internet On.
# Gắn: dataset chứa full_eval_results_200_eagle.zip (kết quả eagle_ref đã xong); bật Kaggle Secret HF_TOKEN (quyền đọc Llama).
# Không cần bundle hay e2e-60. Ước tính ~2,5 giờ: quét 7 cây trên 40 câu (~30 phút), rồi 3 arm trên 200 câu.
STAGES = "ET"
INPUT = Path("/kaggle/input")
BUNDLES = Path("/kaggle/input")
RESUME = None  # Phiên trước hết giờ: gắn output của phiên đó làm input rồi điền thư mục của nó ở đây.
HOURS = 11
URL = "https://github.com/HoangMaizzz/speculative-world-model.git"
REF = "75b9398de002fbdddb0a05a157f99d3e9daaeb8c"

if RESUME and not Path(RESUME).is_dir():
    raise FileNotFoundError(RESUME)
try:
    from kaggle_secrets import UserSecretsClient
    os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")  # không in ra
except Exception as error:
    raise SystemExit(f"Cần Kaggle Secret HF_TOKEN để tải Llama ({type(error).__name__})")

scratch = Path("/kaggle/temp")
scratch.mkdir(parents=True, exist_ok=True)
repo = Path(tempfile.mkdtemp(prefix="eagle_tune_", dir=scratch))

def run(*args):
    subprocess.run(args, cwd=repo, check=True)

run("git", "init", "-q")
run("git", "fetch", "--depth", "1", URL, REF)
run("git", "checkout", "--detach", "-q", "FETCH_HEAD")
revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
resume_args = ["--resume", str(Path(RESUME).resolve())] if RESUME else []
run(sys.executable, "-u", "scripts/kaggle_pipeline.py", "--revision", revision, "--input", str(INPUT),
    "--stages", STAGES, "--hours", str(HOURS), "--bundles", str(BUNDLES), *resume_args)
