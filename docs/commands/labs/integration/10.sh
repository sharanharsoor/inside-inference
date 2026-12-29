docker image inspect \
  ghcr.io/vllm-project/semantic-router/vllm-sr:v0.4.0 \
  envoyproxy/envoy:v1.35.3 redis:7-alpine \
  --format '{{json .RepoTags}} {{.Id}} {{.Os}}/{{.Architecture}}'
export VLLM_SR_STACK_NAME=sr-capstone
export VLLM_SR_PORT_OFFSET=200
cd "$PHASE9/router"
"$SR_CLI" serve --config "$PHASE9/router/config.local-engine.yaml" \
  --replace-active-config --target docker --runtime docker --minimal \
  --router-image ghcr.io/vllm-project/semantic-router/vllm-sr:v0.4.0 \
  --envoy-image envoyproxy/envoy:v1.35.3 \
  --image-pull-policy never
