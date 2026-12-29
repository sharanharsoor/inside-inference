export VLLM_SR_STACK_NAME=sr-capstone
export VLLM_SR_PORT_OFFSET=200
cd "$PHASE9/router"
"$SR_CLI" stop
docker ps -a --filter name=sr-capstone-vllm-sr \
  --format 'table {{.Names}}\t{{.Status}}'
