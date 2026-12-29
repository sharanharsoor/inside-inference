measure_phase7() {
  local label="$1"
  local prompt="$2"
  local concurrency="$3"
  local tokens="$4"
  local base=http://127.0.0.1:8010
  local client="$WORKBOOK_DIR/assets/engine-labs/http_probe.py"
  curl -fsS --max-time 10 "$base/health" || return 1
  "$CUDA_PYTHON" "$client" --base-url "$base" --model lab-engine \
    --prompt "$prompt" --max-tokens "$tokens" --requests 1 --concurrency 1 \
    --output "$RUN7/$label-warmup.jsonl" || return 1
  curl -fsS --max-time 10 "$base/metrics" > "$RUN7/$label-before.prom" || return 1
  "$CUDA_PYTHON" "$client" --base-url "$base" --model lab-engine \
    --prompt "$prompt" --max-tokens "$tokens" --requests 6 --concurrency "$concurrency" \
    --output "$RUN7/$label-measured.jsonl" > "$RUN7/$label-summary.json" || return 1
  cat "$RUN7/$label-summary.json"
  curl -fsS --max-time 10 "$base/metrics" > "$RUN7/$label-after.prom" || return 1
  nvidia-smi --query-gpu=memory.used --format=csv > "$RUN7/$label-memory.csv"
}
measure_phase7 eager 'Explain what a port is in one sentence.' 1 32
