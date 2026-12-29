if [ -n "${SR_RESPONSE_ID:-}" ]; then
  "$SR_LAB_DIR/.venv/bin/python" - <<'PY'
import json, os
from pathlib import Path
request = {'model': 'auto', 'input': 'What order number did I mention? Reply with the order number only.', 'previous_response_id': os.environ['SR_RESPONSE_ID'], 'store': True, 'stream': False, 'max_output_tokens': 128, 'reasoning': {'effort': 'none'}}
(Path(os.environ['SR_EVIDENCE']) / 'turn-b.request.json').write_text(json.dumps(request, indent=2))
PY
curl --silent --show-error --connect-timeout 10 --max-time 90 --retry 0 \
  --dump-header "$SR_EVIDENCE/turn-b.headers.txt" \
  --output "$SR_EVIDENCE/turn-b.response.json" \
  --write-out 'HTTP %{http_code}\n' -H 'Content-Type: application/json' \
  --data-binary @"$SR_EVIDENCE/turn-b.request.json" \
  http://127.0.0.1:8899/v1/responses
  "$SR_LAB_DIR/.venv/bin/python" -m json.tool "$SR_EVIDENCE/turn-b.response.json"
else
  printf '%s\n' 'STOP: create and verify turn A before requesting continuation.' >&2
fi
