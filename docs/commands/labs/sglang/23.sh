"$SG" -B "$TOOLS6/audit_streams.py" --sglang "$R6/online" --vllm "$R6/vllm" \
  --first 2000 --full 4000 --out "$R6/stream-audit.json"
