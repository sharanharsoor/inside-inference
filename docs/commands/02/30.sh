curl -fsS --write-out '\n' http://127.0.0.1:8380/health
docker port book-route-vllm-sr-envoy-container 8899/tcp
for attempt in 1 2 3 4 5 6; do
  lines=$(docker exec book-route-vllm-sr-envoy-container \
    grep -c 'POST /v1/chat/completions' /var/log/envoy_access.log)
  if [ "$lines" -ge 4 ]; then break; fi
  sleep 2
done
docker exec book-route-vllm-sr-envoy-container \
  tail -n 4 /var/log/envoy_access.log | awk '{print $(NF-1)}'
