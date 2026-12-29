export SR_BOOK=$HOME/inference-learning-workbook
export SR_LAB_DIR=$HOME/Projects/learning/inference-lab/sr-from-scratch
export VLLM_SR_STACK_NAME=sr-learning
export VLLM_SR_PORT_OFFSET=0
export VLLM_SR_STATE_ROOT_DIR="$SR_LAB_DIR"
export VLLM_SR_ENVOY_LOG_LEVEL=info
mkdir -p "$SR_LAB_DIR/evidence/phase-01"
cd "$SR_LAB_DIR"
export SR_EVIDENCE="$SR_LAB_DIR/evidence/phase-01/$(date +%Y%m%dT%H%M%S)"
mkdir -p "$SR_EVIDENCE"
