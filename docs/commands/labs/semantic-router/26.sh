if [ -n "${SR_RESPONSE_ID:-}" ]; then
  curl --silent --show-error --max-time 15 \
  --dump-header "$SR_EVIDENCE/turn-a.get.headers.txt" \
  --output "$SR_EVIDENCE/turn-a.get.json" \
  --write-out 'HTTP %{http_code}\n' \
  "http://127.0.0.1:8899/v1/responses/$SR_RESPONSE_ID"
  "$SR_LAB_DIR/.venv/bin/python" -m json.tool "$SR_EVIDENCE/turn-a.get.json"
else
  printf '%s\n' 'STOP: no validated response ID.' >&2
fi
