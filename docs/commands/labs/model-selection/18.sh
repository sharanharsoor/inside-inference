"$SR_CLI" serve \
  --config "$PHASE2/config.domain.yaml" \
  --replace-active-config \
  --target docker --runtime docker --minimal \
  --router-image ghcr.io/vllm-project/semantic-router/vllm-sr:v0.4.0 \
  --envoy-image envoyproxy/envoy:v1.35.3 \
  --image-pull-policy never
