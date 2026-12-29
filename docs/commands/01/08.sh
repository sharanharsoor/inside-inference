python3 "$reader" GET "$key" > "$orders/record.json" &&
python3 - "$orders/record.json" "$first_id" <<'PY'
import json, sys
with open(sys.argv[1]) as f:
    turn = json.load(f)
print("Same ID", turn["id"] == sys.argv[2])
print(turn["input"][0]["role"], turn["input"][0]["content"])
print(turn["output"][0]["role"], turn["output_text"])
print(turn["model"], turn["status"], turn["usage"]["total_tokens"])
PY
