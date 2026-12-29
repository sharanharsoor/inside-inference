docker logs --tail 1000 sr-routing-vllm-sr-router-container 2>&1 \
  | grep -iE 'category|domain|classified|routing_decision' \
  | tail -n 40

docker exec sr-routing-vllm-sr-envoy-container \
  tail -n 5 /var/log/envoy_access.log
