docker exec -i sr-routing-vllm-sr-router-container python3 - <<'PY'
from urllib.request import urlopen
for port in (18001, 18002):
    with urlopen(f"http://host.docker.internal:{port}/health", timeout=5) as response:
        print(port, response.status, response.read().decode())
PY
