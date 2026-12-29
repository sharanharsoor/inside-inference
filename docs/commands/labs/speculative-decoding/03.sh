test -x "$PY3" && test -f "$PHASE3/evidence/tokenization.json" &&
  test -f "$PHASE3/model/model.safetensors" &&
  HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 "$PY3" -B "$LAB7/model_lab.py" \
    --phase3 "$PHASE3" --out "$RUN7/model-lab.json"
