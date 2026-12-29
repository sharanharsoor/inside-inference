docker logs --tail 5000 sr-learning-vllm-sr-router-container 2>&1 \
  | grep -E '"(redis_store_initialized|response_api_initialized)"' \
  | tail -n 2
