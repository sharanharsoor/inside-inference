"$SR_LAB_DIR/.venv/bin/python" "$SR_BOOK/assets/phase-01/gemini_lab.py" serve \
  --config config.workbook.yaml
curl --silent --show-error --include --max-time 10 http://127.0.0.1:8080/health
