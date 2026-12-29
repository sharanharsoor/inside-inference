"$ENGINE_LAB/.venv-metal313/bin/python" \
  "$WORKBOOK/assets/engine-labs/compare_concurrency.py" \
  --lab "$ENGINE_LAB" --concurrency 1 2 4 --requests 8 --max-tokens 64
