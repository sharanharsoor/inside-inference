command -v docker
docker context show
docker ps -a --filter 'name=sr-learning-vllm-sr' \
  --format 'table {{.Names}}\t{{.Image}}\t{{.Status}}\t{{.Ports}}'
curl --silent --show-error --include --max-time 10 http://127.0.0.1:8080/health
