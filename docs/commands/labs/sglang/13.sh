head -n 5 "$R6/online/prefix.jsonl"
grep 'Prefill batch' "$R6/online/server.log" | head -n 11
cat "$R6/online/prefix-summary.json" "$R6/control/prefix-summary.json"
