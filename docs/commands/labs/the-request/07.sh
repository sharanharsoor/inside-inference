docker inspect --format '{{.Name}}: {{json .HostConfig.PortBindings}}' \
  sr-learning-vllm-sr-router-container \
  sr-learning-vllm-sr-envoy-container
