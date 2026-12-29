date -u '+%Y-%m-%dT%H:%M:%SZ'
docker ps -a --filter 'name=sr-learning-vllm-sr' \
  --format 'table {{.Names}}\t{{.Image}}\t{{.Status}}\t{{.Ports}}'
docker inspect --format '{{.Name}} status={{.State.Status}} exit={{.State.ExitCode}} error={{.State.Error}}' \
  sr-learning-vllm-sr-router-container sr-learning-vllm-sr-envoy-container
docker logs --tail 200 sr-learning-vllm-sr-router-container
docker logs --tail 100 sr-learning-vllm-sr-envoy-container
