test "$VLLM_SR_STACK_NAME" = deep-lab && "$SR_CLI" stop
bash "$P9/pool_stop.sh"
docker ps -a --format '{{.Names}} {{.Status}}' | grep -E '^(pool9-|deep-lab-)' || true
