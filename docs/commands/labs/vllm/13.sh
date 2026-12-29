export ENGINE_LAB="$HOME/Projects/learning/inference-lab/engine-lab"
VLLM_PYTHON="$ENGINE_LAB/.venv-metal313/bin/python"
(
  set -e
  curl --noproxy '*' --fail --silent --show-error --max-time 10 \
    --output /dev/null --write-out 'Health HTTP %{http_code}\n' \
    http://127.0.0.1:8010/health
  curl --noproxy '*' --fail --silent --show-error --max-time 10 \
    --output "$ENGINE_LAB/evidence/vllm-models.json" \
    http://127.0.0.1:8010/v1/models
  "$VLLM_PYTHON" -m json.tool "$ENGINE_LAB/evidence/vllm-models.json"
)
