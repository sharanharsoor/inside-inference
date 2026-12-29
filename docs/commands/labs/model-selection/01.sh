export SR_BOOK=$HOME/inference-learning-workbook
export INFERENCE_LAB=$HOME/Projects/learning/inference-lab
export SR_CLI="$INFERENCE_LAB/sr-from-scratch/.venv/bin/vllm-sr"
export SR_PY="$INFERENCE_LAB/sr-from-scratch/.venv/bin/python"
export PHASE2="$INFERENCE_LAB/sr-routing-lab"
export VLLM_SR_STATE_ROOT_DIR="$PHASE2"
export VLLM_SR_STACK_NAME=sr-routing
export VLLM_SR_PORT_OFFSET=10000
mkdir -p "$PHASE2/evidence"
cd "$PHASE2"
"$SR_CLI" --version
docker image inspect ghcr.io/vllm-project/semantic-router/vllm-sr:v0.4.0 envoyproxy/envoy:v1.35.3 \
  --format '{{json .RepoTags}} {{.Id}} {{.Os}}/{{.Architecture}}'
