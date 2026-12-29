export ENGINE_LAB="$HOME/Projects/learning/inference-lab/engine-lab"
export WORKBOOK="$HOME/inference-learning-workbook"
VLLM_PYTHON="$ENGINE_LAB/.venv-metal313/bin/python"
export MODEL_DIR="$ENGINE_LAB/models/qwen05-mlx"
mkdir -p "$ENGINE_LAB/models" "$ENGINE_LAB/evidence"
"$VLLM_PYTHON" --version

"$VLLM_PYTHON" "$WORKBOOK/assets/engine-labs/model_snapshot.py" \
  --repo mlx-community/Qwen2.5-0.5B-Instruct-4bit \
  --output "$MODEL_DIR" \
  --manifest "$ENGINE_LAB/evidence/qwen05-mlx-model.json"
