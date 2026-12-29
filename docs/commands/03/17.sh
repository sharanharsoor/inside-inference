export PHASE3="$(mktemp -d)"
printf 'Lab folder: %s\n' "$PHASE3"
scripts=lab/inference-learning-workbook/assets/phase-03
py="$PHASE3/.venv/bin/python"
uv venv --python 3.12 "$PHASE3/.venv"
uv pip install --python "$py" -r "$scripts/requirements-macos-cpu.txt"
