docker inspect --format 'Image tag={{.Config.Image}} Image ID={{.Image}}' \
  sr-routing-vllm-sr-router-container
docker exec sr-routing-vllm-sr-router-container sh -c '
  uname -m
  ls -lah /app/models
'
