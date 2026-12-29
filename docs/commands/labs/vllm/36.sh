export ENGINE_LAB="$HOME/Projects/learning/inference-lab/engine-lab"

phase48_serve() {
  env -u VLLM_PYTHON HF_HUB_OFFLINE=1 VLLM_METAL_BACKEND=mlx VLLM_MLX_DEVICE=gpu \
    PYTHONUNBUFFERED=1 "$ENGINE_LAB/.venv-metal313/bin/vllm" serve \
    "$ENGINE_LAB/models/qwen05-mlx" \
    --host 127.0.0.1 --port 8010 --served-model-name lab-engine \
    --max-model-len 2048 --max-num-seqs 4 --max-num-batched-tokens "$1" \
    --kv-cache-memory-bytes 268435456 --enable-chunked-prefill \
    --disable-prefix-caching --enable-logging-iteration-details \
    2>&1 | tee -a "$ENGINE_LAB/evidence/phase48-$1.log" | grep -vF 'Iteration('
}

phase48_serve 512
