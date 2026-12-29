cd "$PHASE2"
"$SR_CLI" stop
docker ps -a --filter 'name=sr-routing-vllm-sr' \
  --format 'table {{.Names}}\t{{.Status}}'
