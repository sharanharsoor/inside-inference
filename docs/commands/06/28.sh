printf '%s  %s\n' fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe \
  "$PHASE6_MODEL/model.safetensors" | shasum -a 256 -c -
"$SG" -B "$TOOLS6/radix_replay.py" --model "$PHASE6_MODEL" --out "$R6"
"$SG" -B "$TOOLS6/engine_lab.py" --backend cpu --model "$PHASE6_MODEL" \
  --mode offline --out "$R6/offline"
cat "$R6/offline/offline.json"
