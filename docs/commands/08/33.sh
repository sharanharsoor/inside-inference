sh "$P8/prepare-kind.sh" "$PHASE8" &&
docker --host unix:///var/run/docker.sock pull --platform linux/arm64 python:3.11-slim &&
docker --host unix:///var/run/docker.sock pull --platform linux/arm64 envoyproxy/envoy:v1.35.3 &&
docker --host unix:///var/run/docker.sock pull --platform linux/arm64 ghcr.io/llm-d/llm-d-router-endpoint-picker:v1.0.0
