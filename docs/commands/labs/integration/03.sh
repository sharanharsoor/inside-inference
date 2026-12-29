curl -fsS http://127.0.0.1:18010/health
export RUN9="$HOME/Projects/learning/inference-lab/capstone-$(date +%Y%m%dT%H%M%S)"
mkdir -p "$RUN9"
cd "$RUN9"
cp "$LAB9/route.yaml" config.local-engine.yaml
"$SR_CLI" config validate --config config.local-engine.yaml
"$SR_CLI" serve --config "$PWD/config.local-engine.yaml" \
  --replace-active-config --target docker --runtime docker --minimal \
  --router-image ghcr.io/vllm-project/semantic-router/vllm-sr:v0.4.0 \
  --envoy-image envoyproxy/envoy:v1.35.3 --image-pull-policy never
