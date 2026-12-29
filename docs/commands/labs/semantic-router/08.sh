uv pip install --python "$SR_LAB_DIR/.venv/bin/python" python-dotenv
# export SR_GEMINI_ENV_FILE="$HOME/.config/inference-lab/provider.env"
uv pip freeze --python "$SR_LAB_DIR/.venv/bin/python" > "$SR_EVIDENCE/cli-environment.txt"
