export VLLM_SR_STACK_NAME=sr-routing
export VLLM_SR_PORT_OFFSET=10000
export VLLM_SR_STATE_ROOT_DIR="$PHASE2"

"$SR_CLI" serve \
  --config "$PHASE2/config.domain.math.yaml" \
  --replace-active-config \
  --target docker --runtime docker --minimal \
  --router-image ghcr.io/vllm-project/semantic-router/vllm-sr:v0.4.0 \
  --envoy-image envoyproxy/envoy:v1.35.3 \
  --image-pull-policy never
