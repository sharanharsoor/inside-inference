"$SR_CLI" status
docker ps -a --filter name=sr-capstone-vllm-sr \
  --format 'table {{.Names}}\t{{.Image}}\t{{.Status}}\t{{.Ports}}'
curl --fail --silent --show-error --max-time 10 http://127.0.0.1:8280/health
