export GLOO_SOCKET_IFNAME=lo0
"$SG" -B "$TOOLS6/schema_timing.py" --model "$PHASE6_MODEL" --out "$R6/schema-run"
cat "$R6/schema-run/512/summary.json"
tail -n 1 "$R6/schema-run/512/events.jsonl"
