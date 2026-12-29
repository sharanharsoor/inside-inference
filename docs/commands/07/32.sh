export PHASE3="$RUN7/smollm"
py="$PHASE3/.venv/bin/python"
mkdir -p "$PHASE3"
uv venv --python 3.12 "$PHASE3/.venv"
uv pip install --python "$py" -r "$ASSETS/phase-03/requirements-macos-cpu.txt" safetensors==0.8.0
HF_HUB_OFFLINE=0 "$py" -B "$ASSETS/phase-03/download_tokenizer.py" --lab "$PHASE3"
HF_HUB_OFFLINE=1 "$py" -B "$ASSETS/phase-03/inspect_tokenization.py" --lab "$PHASE3"
