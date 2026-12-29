nvidia-smi
uv venv --python 3.12 "$ENGINE_LAB/.venv-cuda"
uv pip install --python "$ENGINE_LAB/.venv-cuda/bin/python" vllm
export VLLM_PYTHON="$ENGINE_LAB/.venv-cuda/bin/python"
uv pip freeze --python "$VLLM_PYTHON" > "$ENGINE_LAB/evidence/cuda-environment.txt"
"$VLLM_PYTHON" "$WORKBOOK/assets/engine-labs/model_snapshot.py" --repo Qwen/Qwen2.5-0.5B-Instruct --output "$ENGINE_LAB/models/qwen05-hf" --manifest "$ENGINE_LAB/evidence/qwen05-hf-model.json"
export MODEL_DIR="$ENGINE_LAB/models/qwen05-hf"
"$ENGINE_LAB/.venv-cuda/bin/vllm" serve "$MODEL_DIR" --host 127.0.0.1 --port 8010 --served-model-name lab-engine --max-model-len 2048 --max-num-seqs 4 --max-num-batched-tokens 512 --kv-cache-memory-bytes 268435456 --enable-prefix-caching
