docker ps -a --filter 'name=sr-learning-vllm-sr' \
  --format 'table {{.Names}}\t{{.Image}}\t{{.Status}}\t{{.Ports}}'
curl --silent --show-error --output /dev/null --write-out 'Dashboard HTTP %{http_code}\n' \
  --max-time 15 http://127.0.0.1:8700/
open http://127.0.0.1:8700
