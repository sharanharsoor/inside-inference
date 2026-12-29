py="${PHASE3:?Set PHASE3 to your SmolLM2 lab}/.venv/bin/python"
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
printf '%s  %s\n' 5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c \
  "$PHASE3/model/model.safetensors" | shasum -a 256 -c - &&
  "$py" -B "$LAB7/model_lab.py" --phase3 "$PHASE3" --out "$RUN7/model-lab.json" &&
  "$py" -B "$LAB7/build_replay.py" "$RUN7/model-lab.json" "$RUN7/replay.html"
