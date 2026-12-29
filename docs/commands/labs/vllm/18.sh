cat "$SR_BOOK/assets/engine-labs/offline_chat.py"
env -u VLLM_PYTHON HF_HUB_OFFLINE=1 VLLM_METAL_BACKEND=mlx VLLM_MLX_DEVICE=gpu \
  "$VLLM_PYTHON" "$SR_BOOK/assets/engine-labs/offline_chat.py" --lab "$ENGINE_LAB"
