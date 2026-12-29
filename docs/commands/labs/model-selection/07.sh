export VLLM_SR_STACK_NAME=sr-routing
export VLLM_SR_PORT_OFFSET=10000
export VLLM_SR_STATE_ROOT_DIR="$PHASE2"
cd "$PHASE2"
"$SR_CLI" serve --config "$PHASE2/config.routing.yaml" \
  --replace-active-config --target docker --runtime docker --minimal \
  --router-image ghcr.io/vllm-project/semantic-router/vllm-sr:v0.4.0 \
  --envoy-image envoyproxy/envoy:v1.35.3 --image-pull-policy never
curl --include --silent --show-error --max-time 10 http://127.0.0.1:18080/health
docker inspect --format '{{.Name}} {{json .HostConfig.PortBindings}}' \
  sr-routing-vllm-sr-router-container sr-routing-vllm-sr-envoy-container
