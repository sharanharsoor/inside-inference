unset HF_HUB_OFFLINE
"$py" -B "$scripts/model_snapshot.py" \
  --repo Qwen/Qwen2.5-0.5B-Instruct \
  --revision 7ae557604adf67be50417f59c2c2f167def9a775 \
  --output "$RUN/qwen" --manifest "$RUN/qwen.json"
