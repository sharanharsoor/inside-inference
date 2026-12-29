start_phase7_engine() {
  local label="$1"
  shift
  "$VLLM_BIN" serve "$MODEL_DIR" \
    --served-model-name lab-engine --host 127.0.0.1 --port 8010 \
    --max-model-len 2048 --max-num-seqs 4 --gpu-memory-utilization 0.7 \
    "$@" 2>&1 | tee "$RUN7/$label-server.log"
}
start_phase7_engine eager --enforce-eager
