uv venv --python 3.12 "$SR_LAB_DIR/.venv"
uv pip install --python "$SR_LAB_DIR/.venv/bin/python" 'vllm-sr==0.4.0'
"$SR_LAB_DIR/.venv/bin/vllm-sr" --version
"$SR_LAB_DIR/.venv/bin/vllm-sr" serve --help
