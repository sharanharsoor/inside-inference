for mode in online control; do
  "$SG" -B "$TOOLS6/engine_lab.py" --backend cpu --model "$PHASE6_MODEL" \
    --mode "$mode" --port 18017 --out "$R6/$mode" || break
  "$SG" -B "$TOOLS6/scheduler_trace.py" --run "$R6/$mode" || break
  cat "$R6/$mode/prefix-summary.json"
done
