"$SG" -B "$TOOLS6/engine_lab.py" --backend cpu --model "$PHASE6_MODEL" \
  --mode offline --out "$R6/offline"
cat "$R6/offline/offline.json"
