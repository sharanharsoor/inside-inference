for mode in subject math; do
  python3 -B tools/route_lab.py "$mode" &&
  python3 -B tools/route_questions.py "$mode" \
    "$ROUTING_LAB/$mode.json" || break
done
docker logs book-route-vllm-sr-router-container 2>&1 \
  | grep -E '"model_binding_ready"|"routing_decision"' | tail -n 6
