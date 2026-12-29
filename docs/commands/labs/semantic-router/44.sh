sr_cli stop --target docker --runtime docker
docker ps -a --filter 'name=sr-learning-vllm-sr' \
  --format 'table {{.Names}}\t{{.Status}}'
