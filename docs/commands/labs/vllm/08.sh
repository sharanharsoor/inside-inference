VLLM_PYTHON="$ENGINE_LAB/.venv-metal313/bin/python"
"$ENGINE_LAB/.venv-metal313/bin/vllm" --version
uv pip freeze --python "$VLLM_PYTHON" \
  > "$ENGINE_LAB/evidence/metal-environment.txt"
"$VLLM_PYTHON" "$WORKBOOK/assets/engine-labs/inspect_runtime.py" \
  --output "$ENGINE_LAB/evidence/metal-runtime.json"
"$ENGINE_LAB/.venv-metal313/bin/vllm" serve --help \
  > "$ENGINE_LAB/evidence/metal-serve-help.txt"
