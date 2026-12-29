sr_redis() {
  docker exec sr-learning-vllm-sr-redis redis-cli -e --raw -n 0 "$@"
}
sr_redis PING
