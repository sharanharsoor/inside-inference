docker exec sr-learning-vllm-sr-envoy-container \
  grep -nE 'address:|port_value:|sni:' /etc/envoy/envoy.yaml
