python3 -B "$P9/capstone.py" --stage restored --output no-adapter.json
docker logs --tail 1000 sr-capstone-vllm-sr-router-container 2>&1 \
  | grep -E '"(routing_decision|neutral_response_decode_failed)"' | tail -n 5
