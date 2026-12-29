(
  set -o pipefail
  unset VLLM_PYTHON
  VLLM_METAL_BACKEND=mlx VLLM_MLX_DEVICE=gpu HF_HUB_OFFLINE=1 \
    "$ENGINE_LAB/.venv-metal313/bin/vllm" serve "$MODEL_DIR" \
      --host 127.0.0.1 --port 8010 --served-model-name lab-engine \
      --max-model-len 2048 --max-num-seqs 4 --max-num-batched-tokens 512 \
      --kv-cache-memory-bytes 268435456 --enable-prefix-caching \
      2>&1 | tee "$ENGINE_LAB/evidence/vllm-metal-server.log"
)
