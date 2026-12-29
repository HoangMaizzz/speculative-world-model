from pathlib import Path
import subprocess
import sys
import tempfile


# MimirDraft, phiên 13: phần còn lại của kịch bản 9 (P190-P197, P165-P168). 300 câu holdout, Qwen 1.5B -> 7B, 9 cấu hình trong một phiên:
# mốc "không bộ nhớ" với chi phí riêng, selection với kho bỏ 7 văn bản trùng, reference rule so với luật chi phí cũ. Khoảng 6 giờ.
# GPU T4 x2, Internet On, KHÔNG cần token, KHÔNG cần gắn dataset. Nên chạy bằng Save Version (Save & Run All).
RESUME = None  # Phiên trước hết giờ: gắn output của phiên đó làm input rồi điền thư mục của nó ở đây, ví dụ "/kaggle/input/ten-output".
HOURS = 11.3
URL = "https://github.com/HoangMaizzz/speculative-world-model.git"
REF = "4587c0b34c94fe189af193113cb91cb32a2b2a36"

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
run(sys.executable, "-u", "scripts/kaggle_mimir.py", "--revision", revision, "--session", "13", "--hours", str(HOURS), *resume_args)
# Xong thì tải về một file: /kaggle/working/mimir_s13/mimir_session13.zip
