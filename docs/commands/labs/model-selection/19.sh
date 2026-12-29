docker logs --tail 600 sr-routing-vllm-sr-router-container 2>&1 \
  | grep -iE 'domain|category|mmbert|classifier|error|failed' \
  | tail -n 40
