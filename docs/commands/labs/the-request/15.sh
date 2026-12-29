command -v vllm-sr
test -x "$SR_LAB_DIR/.venv/bin/vllm-sr"
"$SR_LAB_DIR/.venv/bin/vllm-sr" --version \
  | tee "$PHASE0_EVIDENCE/isolated-cli-version.txt"
"$SR_LAB_DIR/.venv/bin/python" --version \
  | tee "$PHASE0_EVIDENCE/python-version.txt"
