export SR_EVIDENCE
unset SR_RESPONSE_ID SR_RESPONSE_KEY
if SR_RESPONSE_ID=$(
  "$SR_LAB_DIR/.venv/bin/python" - <<'PY'
import json, os, re
from pathlib import Path
r = json.loads((Path(os.environ['SR_EVIDENCE']) / 'turn-a.response.json').read_text())
assert r.get('object') == 'response' and r.get('status') == 'completed', 'No completed response object'
assert re.fullmatch(r'resp_[A-Za-z0-9_-]+', r.get('id', '')), 'No valid response ID'
print(r['id'])
PY
); then
  export SR_RESPONSE_ID
  export SR_RESPONSE_KEY="sr:response:$SR_RESPONSE_ID"
  printf 'Response ID: %s\n' "$SR_RESPONSE_ID"
else
  unset SR_RESPONSE_ID SR_RESPONSE_KEY
  printf '%s\n' 'STOP: no validated response object. Do not run dependent storage or continuation steps.' >&2
fi
