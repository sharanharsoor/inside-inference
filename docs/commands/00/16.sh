(
  unset GOOGLE_API_KEY SR_GEMINI_ENV_FILE
  "$SR_LAB_DIR/.venv/bin/python" "$SR_BOOK/assets/phase-01/gemini_lab.py" \
    serve --lab "$SR_LAB_DIR" --config config.workbook.yaml
)
