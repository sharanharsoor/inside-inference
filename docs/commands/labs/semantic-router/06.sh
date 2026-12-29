sr_cli() { "$SR_LAB_DIR/.venv/bin/vllm-sr" "$@"; }
sr_cli --version > "$SR_EVIDENCE/cli-version.txt"
uv pip freeze --python "$SR_LAB_DIR/.venv/bin/python" > "$SR_EVIDENCE/cli-environment.txt"
