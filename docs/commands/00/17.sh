docker image ls --digests --filter 'reference=ghcr.io/vllm-project/semantic-router/*'
docker ps -a --filter name=sr-learning-vllm-sr \
  --format 'table {{.Names}}\t{{.Status}}\t{{.Ports}}'
