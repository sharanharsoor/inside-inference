curl --include --silent --show-error --max-time 5 http://127.0.0.1:8280/health
docker logs --tail 100 sr-capstone-vllm-sr-router-container 2>&1
