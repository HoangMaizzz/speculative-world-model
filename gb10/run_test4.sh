#!/usr/bin/env bash
# MimirDraft test 4 (target 32B) on a GB10. No root, no Docker, no Hugging Face token. See HUONG_DAN.md.
#   ./run_test4.sh setup     build ./env (skipped when the environment of an older package is found)
#   ./run_test4.sh start     check, download the models, run; in the background, survives a closed SSH session
#   ./run_test4.sh status    progress and time left
#   ./run_test4.sh log       follow the log (Ctrl-C leaves the run alone)
#   ./run_test4.sh stop      stop this run only; `start` continues where it stopped
#   ./run_test4.sh check | download | run    one step in the foreground
# Optional: HF_CACHE=/other/disk/hf, SWM_ENV=/path/to/env, SWM_WAIT_IDLE=1 (wait until no other process uses the GPU)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="$HERE/results"; LOG="$OUT/run.log"; PID="$OUT/run.pid"
mkdir -p "$OUT"
ENV_DIR="${SWM_ENV:-}"
if [ -z "$ENV_DIR" ]; then
  ENV_DIR="$HERE/env"
  for old in "$HERE/env" "$HERE/../gb10_package/env"; do
    if [ -f "$old/swm/.done" ]; then ENV_DIR="$(cd "$old" && pwd)"; break; fi
  done
fi
PY="$ENV_DIR/swm/bin/python"
export SWM_ROOT="$HERE" SWM_DEVICE=gb10 HF_HOME="${HF_CACHE:-$HOME/.cache/huggingface}" HF_HUB_DISABLE_TELEMETRY=1
export PYTHONPATH="$HERE/repo/src:$HERE/repo/scripts" TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1
unset SWM_PROMPT_LIMIT || true

need_env() { [ -x "$PY" ] || { echo "Chưa có môi trường. Chạy ./run_test4.sh setup trước."; exit 1; }; }
running() { [ -f "$PID" ] && kill -0 "$(cat "$PID")" 2>/dev/null && grep -qa run_test4 "/proc/$(cat "$PID")/cmdline" 2>/dev/null; }
step() { "$PY" "$HERE/repo/scripts/mimir_gb10.py" "$@" --output "$OUT"; }

case "${1:-help}" in
  setup)
    if [ -f "$ENV_DIR/swm/.done" ]; then echo "Dùng lại môi trường có sẵn: $ENV_DIR"
    else SWM_SKIP_EAGLE=1 bash "$HERE/repo/gb10/setup_native.sh" "$HERE" 2>&1 | tee -a "$OUT/setup.log"; fi ;;
  check|download) need_env; step "$1" ;;
  run) need_env; step run --revision "$(cat "$HERE/repo/REVISION.txt")" ;;
  all) need_env; step check; step download; step run --revision "$(cat "$HERE/repo/REVISION.txt")" ;;
  start)
    need_env
    if running; then echo "Đang chạy rồi (PID $(cat "$PID")). Xem: ./run_test4.sh status"; exit 0; fi
    setsid nohup bash "$HERE/run_test4.sh" all >> "$LOG" 2>&1 < /dev/null &
    echo $! > "$PID"
    sleep 3
    running && echo "Đã chạy nền (PID $(cat "$PID")). Xem tiến độ: ./run_test4.sh status" || { echo "Không chạy được, xem cuối $LOG:"; tail -20 "$LOG"; exit 1; } ;;
  status)
    need_env
    if running; then echo "Đang chạy (PID $(cat "$PID"))."; else echo "Không có tiến trình nào đang chạy."; fi
    step status
    echo "--- cuối log"; tail -n 5 "$LOG" 2>/dev/null || true ;;
  log) tail -n 40 -f "$LOG" ;;
  stop)
    if running; then kill -TERM -- "-$(cat "$PID")"; echo "Đã dừng. Chạy tiếp: ./run_test4.sh start"; else echo "Không có tiến trình nào đang chạy."; fi ;;
  *) sed -n '2,10p' "$HERE/run_test4.sh"; exit 1 ;;
esac
