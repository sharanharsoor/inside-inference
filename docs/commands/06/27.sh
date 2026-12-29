export PHASE6_MODEL="$S6/qwen05"
HF_HUB_OFFLINE=0 "$SG" -B "$BOOK/assets/engine-labs/model_snapshot.py" \
  --repo Qwen/Qwen2.5-0.5B-Instruct \
  --revision 7ae557604adf67be50417f59c2c2f167def9a775 \
  --output "$PHASE6_MODEL" --manifest "$R6/model.json"
