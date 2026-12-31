#!/usr/bin/env bash
# MimirDraft with selection on a GB10: scenario 10 (parts A, B) and scenario 12 (part C). No root, no Docker. See HUONG_DAN.md.
#   ./run_select.sh setup     build ./env (skipped when the environment of an older package is found)
#   ./run_select.sh start     check, download the models, run; in the background, survives a closed SSH session
#   ./run_select.sh status    progress and time left
#   ./run_select.sh log       follow the log (Ctrl-C leaves the run alone)
#   ./run_select.sh stop      stop this run only; `start` continues where it stopped
#   ./run_select.sh check | download | run    one step in the foreground
# Part B (Llama, DFlash) needs a Hugging Face token when the Llama models are not on this machine yet:
#   read -rs HF_TOKEN && export HF_TOKEN      in the same terminal, before `start`; it is never written to disk
# Optional: PARTS=A, PARTS=AC, ... with start (default ABC; part C needs a finished part A), HF_CACHE=/other/disk/hf, SWM_ENV=/path/to/env, SWM_WAIT_IDLE=1 (wait until no other process uses the GPU)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="$HERE/results"; LOG="$OUT/run.log"; PID="$OUT/run.pid"
mkdir -p "$OUT"
ENV_DIR="${SWM_ENV:-}"
if [ -z "$ENV_DIR" ]; then
  ENV_DIR="$HERE/env"
  for old in "$HERE/env" "$HERE/../gb10_main/env" "$HERE/../gb10_test4/env" "$HERE/../gb10_package/env"; do
    if [ -f "$old/swm/.done" ]; then ENV_DIR="$(cd "$old" && pwd)"; break; fi
  done
fi
PY="$ENV_DIR/swm/bin/python"
export SWM_ROOT="$HERE" SWM_DEVICE=gb10 HF_HOME="${HF_CACHE:-$HOME/.cache/huggingface}" HF_HUB_DISABLE_TELEMETRY=1
export PYTHONPATH="$HERE/repo/src:$HERE/repo/scripts" TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1
unset SWM_PROMPT_LIMIT || true

need_env() { [ -x "$PY" ] || { echo "Chưa có môi trường. Chạy ./run_select.sh setup trước."; exit 1; }; }
running() { [ -f "$PID" ] && kill -0 "$(cat "$PID")" 2>/dev/null && grep -qa run_select "/proc/$(cat "$PID")/cmdline" 2>/dev/null; }
[ -n "${PARTS:-}" ] || PARTS="$(cat "$OUT/parts.txt" 2>/dev/null || echo ABC)"
export PARTS
step() { "$PY" "$HERE/repo/scripts/mimir_gb10_select.py" "$@" --output "$OUT"; }
run_parts() { local p; for p in $(echo "$PARTS" | tr -cd 'ABCabc' | tr 'abc' 'ABC' | fold -w1 | sort -u); do step run --parts "$p" --revision "$(cat "$HERE/repo/REVISION.txt")"; done; }

case "${1:-help}" in
  setup)
    if [ -f "$ENV_DIR/swm/.done" ]; then echo "Dùng lại môi trường có sẵn: $ENV_DIR"
    else SWM_SKIP_EAGLE=1 bash "$HERE/repo/gb10/setup_native.sh" "$HERE" 2>&1 | tee -a "$OUT/setup.log"; fi ;;
  check|download) need_env; step "$1" --parts "$PARTS" ;;
  run) need_env; run_parts ;;
  all) need_env; step check --parts "$PARTS"; step download --parts "$PARTS"; run_parts; step status --parts "$PARTS" ;;
  start)
    need_env
    if running; then echo "Đang chạy rồi (PID $(cat "$PID")). Xem: ./run_select.sh status"; exit 0; fi
    echo "$PARTS" > "$OUT/parts.txt"
    setsid nohup bash "$HERE/run_select.sh" all >> "$LOG" 2>&1 < /dev/null &
    echo $! > "$PID"
    sleep 3
    running && echo "Đã chạy nền (PID $(cat "$PID")). Xem tiến độ: ./run_select.sh status" || { echo "Không chạy được, xem cuối $LOG:"; tail -20 "$LOG"; exit 1; } ;;
  status)
    need_env
    if running; then echo "Đang chạy (PID $(cat "$PID"))."; else echo "Không có tiến trình nào đang chạy."; fi
    step status --parts "$PARTS"
    echo "--- cuối log"; tail -n 5 "$LOG" 2>/dev/null || true ;;
  log) tail -n 40 -f "$LOG" ;;
  stop)
    if running; then kill -TERM -- "-$(cat "$PID")"; echo "Đã dừng. Chạy tiếp: ./run_select.sh start"; else echo "Không có tiến trình nào đang chạy."; fi ;;
  *) sed -n '2,13p' "$HERE/run_select.sh"; exit 1 ;;
esac
