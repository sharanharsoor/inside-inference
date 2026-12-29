unset HF_HUB_OFFLINE
export CPU_MODEL="$RUN/qwen"
uv venv --python 3.12 "$RUN/hub" &&
uv pip install --python "$RUN/hub/bin/python" huggingface_hub==1.33.0 &&
"$RUN/hub/bin/python" -B "$BOOK/assets/engine-labs/model_snapshot.py" \
  --repo Qwen/Qwen2.5-0.5B-Instruct \
  --revision 7ae557604adf67be50417f59c2c2f167def9a775 \
  --output "$CPU_MODEL" --manifest "$RUN/qwen.json"
