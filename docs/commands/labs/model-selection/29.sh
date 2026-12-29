export D3_LAB="$HOME/Projects/learning/inference-lab/decision-model-lab"
export SR_BOOK="$HOME/inference-learning-workbook"
mkdir -p "$D3_LAB/evidence"
cd "$D3_LAB"

if [ -e "$D3_LAB/.venv" ]; then
  "$D3_LAB/.venv/bin/python" --version
else
  uv venv --python 3.12 "$D3_LAB/.venv"
fi
