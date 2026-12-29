"$SG" -B "$TOOLS6/engine_lab.py" --backend cpu --model "$PHASE6_MODEL" \
  --mode online --port 18017 --out "$R6/online"
cat "$R6/online/metadata.json" "$R6/online/first.json"
