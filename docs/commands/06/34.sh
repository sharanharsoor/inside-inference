curl --fail --silent --show-error --max-time 10 http://127.0.0.1:18010/health &&
  "$SG" -B "$TOOLS6/probes.py" --engine vllm --port 18010 --out "$R6/vllm"
"$SG" -B "$TOOLS6/review.py" --replay "$R6/radix-replay.json" \
  --online "$R6/online" --control "$R6/control" --vllm "$R6/vllm" \
  --output "$R6/comparison.json"
"$SG" -B "$TOOLS6/audit_streams.py" --sglang "$R6/online" --vllm "$R6/vllm" \
  --first 2000 --full 4000 --out "$R6/stream-audit.json"
