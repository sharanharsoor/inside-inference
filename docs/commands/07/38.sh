QWEN4="$RUN7/qwen05-mlx"
HF_HUB_OFFLINE=0 "$py" -B "$ASSETS/engine-labs/model_snapshot.py" \
  --repo mlx-community/Qwen2.5-0.5B-Instruct-4bit \
  --revision a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3 \
  --output "$QWEN4" --manifest "$RUN7/qwen-manifest.json"
