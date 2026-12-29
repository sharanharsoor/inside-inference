export WORKBOOK="$HOME/inference-learning-workbook"
export ENGINE_LAB="$HOME/Projects/learning/inference-lab/engine-lab"
export CPU_MODEL="$ENGINE_LAB/models/qwen05-hf"
export PHASE54_MODEL_ROOT=/models/qwen05-hf PHASE54_PORT=18010 PHASE54_BLOCK=32
export PHASE54_BYTES=268435456
export PAIR="$ENGINE_LAB/evidence/kv/phase54-cpu-$(date +%Y%m%dT%H%M%S)"
export TOOLS="$WORKBOOK/assets/engine-labs"
export LAB_PY="$ENGINE_LAB/.venv-metal313/bin/python"
mkdir -p "$PAIR" "$CPU_MODEL"
"$LAB_PY" - <<'PY'
import os
from huggingface_hub import snapshot_download
snapshot_download("Qwen/Qwen2.5-0.5B-Instruct",
    revision="7ae557604adf67be50417f59c2c2f167def9a775",
    local_dir=os.environ["CPU_MODEL"],
    allow_patterns=["*.json","*.safetensors","*.txt","LICENSE"])
PY
docker pull --platform linux/arm64 vllm/vllm-openai-cpu:v0.35.0
docker image inspect vllm/vllm-openai-cpu:v0.35.0 --format '{{.RepoDigests}}'
