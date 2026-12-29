"$SG" -B "$TOOLS6/engine_lab.py" --backend cpu --model "$PHASE6_MODEL" \
  --mode control --port 18017 --out "$R6/control"
cat "$R6/control/metadata.json"
