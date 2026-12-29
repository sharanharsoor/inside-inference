python3 "$LAB9/capstone.py" --stage healthy --output healthy.json
docker exec sr-capstone-vllm-sr-envoy-container tail -n 5 /var/log/envoy_access.log
docker logs --tail 250 sr-capstone-vllm-sr-router-container 2>&1 | grep -E 'routing_decision|neutral_response_decode_failed'
