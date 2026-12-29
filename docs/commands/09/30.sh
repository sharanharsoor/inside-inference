for image in \
  ghcr.io/vllm-project/semantic-router/vllm-sr:v0.4.0 \
  envoyproxy/envoy:v1.35.3 redis:7-alpine python:3.11-slim \
  ghcr.io/llm-d/llm-d-router-endpoint-picker:v1.0.0 \
  vllm/vllm-openai-cpu:v0.35.0
do
  docker pull "$image" &&
  docker image inspect --format '{{.Id}} {{json .RepoDigests}}' "$image" \
    >> "$RUN/images.txt" || break
done
cat "$RUN/images.txt"
