"$ENGINE_LAB/.venv-metal313/bin/python" -B \
  "$scripts/continuous_batching.py" --lab "$ENGINE_LAB"
"$ENGINE_LAB/.venv-metal313/bin/python" -B \
  "$scripts/compare_concurrency.py" --lab "$ENGINE_LAB" --concurrency 1 2 4
