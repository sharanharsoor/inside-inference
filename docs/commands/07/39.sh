python3 -B "$LAB7/weight_file.py" --model "$QWEN4" > "$RUN7/weight-file.json" &&
  python3 -m json.tool "$RUN7/weight-file.json"
