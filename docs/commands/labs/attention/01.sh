export SR_BOOK="$HOME/inference-learning-workbook"
export INFERENCE_LAB="$HOME/Projects/learning/inference-lab"
export PHASE3="$INFERENCE_LAB/inference-foundations"
export PHASE3_MODEL_ID=HuggingFaceTB/SmolLM2-135M-Instruct
export PHASE3_MODEL_REVISION=12fd25f77366fa6b3b4b768ec3050bf629380bac
mkdir -p "$PHASE3/evidence"
uv venv --python 3.12 "$PHASE3/.venv"
uv pip install --python "$PHASE3/.venv/bin/python" \
  -r "$SR_BOOK/assets/phase-03/requirements-macos-cpu.txt"
uv pip freeze --python "$PHASE3/.venv/bin/python" \
  > "$PHASE3/evidence/python-environment.txt"
