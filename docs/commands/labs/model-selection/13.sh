"$SR_HF" download "$SR_MODEL_REPO" \
  config.json tokenizer.json category_mapping.json model.safetensors \
  --revision "$SR_MODEL_REV" \
  --local-dir "$SR_MODEL_DIR" \
  --dry-run
