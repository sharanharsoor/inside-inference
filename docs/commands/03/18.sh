"$py" -B "$scripts/download_tokenizer.py" --lab "$PHASE3"
HF_HUB_OFFLINE=1 "$py" -B "$scripts/inspect_tokenization.py" --lab "$PHASE3"
