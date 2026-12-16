#!/usr/bin/env bash
set -euo pipefail
# Sustained GPU power (Watts) and energy efficiency (GFLOP/Joule) logger.
# Usage: measure_power.sh <nvidia|amd> <binary> <N> <native|s> <iters>
VENDOR="$1"
BIN="$2"
N="$3"
MODE="$4"
ITERS="$5"
LOG="/tmp/rgsm_pwr_$$.log"

if [ "$VENDOR" = "nvidia" ]; then
  GPU_SEL="${CUDA_VISIBLE_DEVICES:-0}"
  GPU_SEL="${GPU_SEL%%,*}"
  if ! nvidia-smi -i "$GPU_SEL" --query-gpu=power.draw --format=csv,noheader,nounits >/dev/null 2>&1; then
    GPU_SEL="0"
  fi
  nvidia-smi -i "$GPU_SEL" --query-gpu=power.draw --format=csv,noheader,nounits -lms 100 > "$LOG" 2>/dev/null &
else
  (
    while true; do
      /opt/rocm/bin/rocm-smi --showpower 2>/dev/null \
        | awk '/Average Graphics Package Power/ {print $NF}'
      sleep 0.1
    done
  ) > "$LOG" &
fi
PID=$!
sleep 0.3
OUT=$("$BIN" --sustained "$N" "$MODE" "$ITERS")
sleep 0.2
kill "$PID" 2>/dev/null || true
wait "$PID" 2>/dev/null || true

AVG_W=$(awk '{if($1+0>10){s+=$1;n++}} END{if(n>0) printf "%.2f", s/n; else print "0.00"}' "$LOG")
MAX_W=$(awk '{if($1+0>m) m=$1} END{printf "%.2f", m+0}' "$LOG")
SAMPLES=$(awk '{if($1+0>10) n++} END{print n+0}' "$LOG")
rm -f "$LOG"

TFLOPS=$(echo "$OUT" | sed -n 's/.*"tflops":\([0-9.]*\).*/\1/p')
SEC=$(echo "$OUT" | sed -n 's/.*"sec":\([0-9.]*\).*/\1/p')
GFLOP_J=$(awk -v tf="$TFLOPS" -v w="$AVG_W" 'BEGIN{if(w>0) printf "%.2f", (tf*1000.0)/w; else print "0.00"}')
printf '{"vendor":"%s","host":"%s","N":%s,"mode":"%s","iters":%s,"sec":%s,"avg_w":%s,"max_w":%s,"samples":%s,"tflops":%s,"gflop_per_joule":%s}\n' \
  "$VENDOR" "$(hostname -s)" "$N" "$MODE" "$ITERS" "$SEC" "$AVG_W" "$MAX_W" "$SAMPLES" "$TFLOPS" "$GFLOP_J"
