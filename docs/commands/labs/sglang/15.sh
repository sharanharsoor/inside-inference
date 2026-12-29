sed -n '103,171p' "$SRT/layers/attention/torch_native_backend.py"
"$SG" -B "$TOOLS6/attention_shape.py" --output "$R6/attention-shape.json"
cat "$R6/attention-shape.json"
