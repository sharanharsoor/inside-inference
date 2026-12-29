export ENGINE_LAB="$HOME/Projects/learning/inference-lab/engine-lab"
export WORKBOOK="$HOME/inference-learning-workbook"

phase48_probe() {
  "$ENGINE_LAB/.venv-metal313/bin/python" \
    "$WORKBOOK/assets/engine-labs/chunked_prefill.py" \
    --lab "$ENGINE_LAB" --budget "$1"
}

phase48_probe 512
