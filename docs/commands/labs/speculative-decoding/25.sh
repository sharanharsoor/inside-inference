export CUDA_PYTHON="$ENGINE_LAB/.venv-cuda/bin/python"
export VLLM_BIN="$ENGINE_LAB/.venv-cuda/bin/vllm"
export MODEL_DIR="$ENGINE_LAB/models/qwen05-hf"
test -x "$VLLM_BIN" && test -f "$MODEL_DIR/config.json"
"$VLLM_BIN" --version
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv
"$VLLM_BIN" serve --help=all > "$RUN7/serve-help.txt"
grep -Ei 'enforce-eager|speculative-config|tensor-parallel-size' "$RUN7/serve-help.txt"
