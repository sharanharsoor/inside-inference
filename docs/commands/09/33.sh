export VLLM_SR_STACK_NAME=sr-capstone VLLM_SR_PORT_OFFSET=200
start_lab_gateway() {
  "$SR_CLI" config validate --config "$PWD/$1" &&
  "$SR_CLI" serve --config "$PWD/$1" --replace-active-config \
    --target docker --runtime docker --minimal \
    --router-image ghcr.io/vllm-project/semantic-router/vllm-sr:v0.4.0 \
    --envoy-image envoyproxy/envoy:v1.35.3 --image-pull-policy never
}
curl -fsS http://127.0.0.1:18010/v1/models && start_lab_gateway route.yaml
