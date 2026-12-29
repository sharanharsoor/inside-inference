export SR_BOOK="$HOME/inference-learning-workbook"
export PHASE2="$HOME/Projects/learning/inference-lab/sr-routing-lab"
export SR_CLI="$HOME/Projects/learning/inference-lab/sr-from-scratch/.venv/bin/vllm-sr"
export VLLM_SR_STACK_NAME=sr-routing
export VLLM_SR_PORT_OFFSET=10000
export VLLM_SR_STATE_ROOT_DIR="$PHASE2"
cd "$PHASE2"

cp "$SR_BOOK/assets/phase-02/config.domain.yaml" "$PHASE2/config.domain.yaml"
"$SR_CLI" config validate --config "$PHASE2/config.domain.yaml"
