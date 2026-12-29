export BOOK="$HOME/inference-learning-workbook"
export ROOT_LAB="$HOME/Projects/learning/inference-lab"
export SR_CLI="$ROOT_LAB/sr-from-scratch/.venv/bin/vllm-sr"
export PHASE3="$ROOT_LAB/inference-foundations"
export D3_LAB="$ROOT_LAB/decision-model-lab"
export VELA_DOMAIN="$ROOT_LAB/sr-routing-lab/models/Vela-1.0-Encoder-307M-Domain"
export QWEN_HF="$ROOT_LAB/engine-lab/models/qwen05-hf"
export VLLM_SR_STACK_NAME=deep-lab VLLM_SR_PORT_OFFSET=300
"$SR_CLI" --version
docker ps -a --filter name=deep-lab --filter name=pool9- --format '{{.Names}} {{.Status}}'
for port in 8380 8381 9199 9490 50351 6679 18001 18002 18010 18011; do
  lsof -nP -iTCP:"$port" -sTCP:LISTEN || true
done
