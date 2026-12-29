docker exec sr-capstone-vllm-sr-router-container python3 -c \
  'import urllib.request; print(urllib.request.urlopen("http://host.docker.internal:8010/v1/models", timeout=5).status)'
