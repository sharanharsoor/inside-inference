docker inspect --format '{{.Name}} {{json .HostConfig.PortBindings}}' \
  sr-learning-vllm-sr-router-container sr-learning-vllm-sr-envoy-container
docker inspect --format '{{.Name}} {{range $n, $_ := .NetworkSettings.Networks}}{{$n}} {{end}}' \
  sr-learning-vllm-sr-envoy-container sr-learning-vllm-sr-router-container \
  sr-learning-vllm-sr-redis
