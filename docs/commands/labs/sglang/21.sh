export GLOO_SOCKET_IFNAME=lo0
"$SG" -B "$TOOLS6/radix_pressure.py" --model "$PHASE6_MODEL" --out "$R6/pressure"
"$SG" -B "$TOOLS6/check_pressure.py" --run "$R6/pressure"
cat "$R6/pressure/256/events.jsonl"
grep -E 'Schedule prefill:|Prefill batch' "$R6/pressure/256/server.log" | head -n 20
