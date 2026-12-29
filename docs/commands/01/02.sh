first_id="$(python3 - "$orders/a.json" <<'PY'
import json, re, sys
with open(sys.argv[1]) as f:
    a = json.load(f)
if a.get("status") != "completed":
    raise SystemExit("The first response did not complete")
if not re.fullmatch(r"resp_[A-Za-z0-9_-]+", a.get("id") or ""):
    raise SystemExit("Unexpected response ID")
print(a["id"])
PY
)" &&
python3 - "$orders/a.json" <<'PY'
import json, sys
with open(sys.argv[1]) as f:
    a = json.load(f)
print(a["model"], a["status"], a["output_text"])
print(a["usage"]["input_tokens"], a["usage"]["output_tokens"])
PY
