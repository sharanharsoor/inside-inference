docker exec sr-routing-vllm-sr-envoy-container \
  grep -nE -B 3 -A 3 'port_value:[[:space:]]*(18001|18002)' /etc/envoy/envoy.yaml
