for mode in semantic relaxed; do
  python3 -B tools/route_lab.py "$mode" &&
  python3 -B "$assets/cache_trials.py" \
    "$ROUTING_LAB/$mode-full.json" || break
  docker logs book-route-vllm-sr-router-container 2>&1 \
    | grep '"cache_hit"' | grep '"similarity"' \
    | tee "$ROUTING_LAB/$mode-hits.txt"
done
