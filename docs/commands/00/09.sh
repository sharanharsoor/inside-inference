umask 077
export SR_BOOK="$PWD/lab/inference-learning-workbook"
SR_LAB_DIR=$(mktemp -d "$HOME/first-gateway.XXXXXXXX") || exit 1
export SR_LAB_DIR
export SR_CLI="$SR_LAB_DIR/.venv/bin/vllm-sr"
export VLLM_SR_STACK_NAME=sr-learning VLLM_SR_PORT_OFFSET=0
export VLLM_SR_STATE_ROOT_DIR="$SR_LAB_DIR"

uv venv --python 3.12 "$SR_LAB_DIR/.venv"
uv pip install --python "$SR_LAB_DIR/.venv/bin/python" 'vllm-sr==0.4.0'
"$SR_CLI" --version
