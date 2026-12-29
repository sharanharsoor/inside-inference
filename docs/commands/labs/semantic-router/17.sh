docker exec sr-learning-vllm-sr-envoy-container \
  grep -nE 'address:|port_value:|sni:' /etc/envoy/envoy.yaml
docker logs --tail 1000 sr-learning-vllm-sr-router-container 2>&1 \
  | grep -F '"routing_decision"' | tail -n 5
docker exec sr-learning-vllm-sr-envoy-container tail -n 5 /var/log/envoy_access.log
