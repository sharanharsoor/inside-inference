docker inspect \
  --format '{{.Name}}: {{range $name, $network := .NetworkSettings.Networks}}{{$name}} {{end}}' \
  sr-learning-vllm-sr-router-container \
  sr-learning-vllm-sr-envoy-container \
  sr-learning-vllm-sr-redis
