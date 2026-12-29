export WORKBOOK="$PWD"
export LEARN_ROOT="$HOME/Projects/learning/inference-lab"
export PHASE3="$LEARN_ROOT/inference-foundations"
mkdir -p "$LEARN_ROOT/engine-lab/evidence/kv"
export TIMING="$(mktemp -d "$LEARN_ROOT/engine-lab/evidence/kv/timed-XXXXXX")"
HF_HUB_OFFLINE=1 "$PHASE3/.venv/bin/python" -B \
  "$WORKBOOK/assets/phase-05/transfer_benchmark.py" \
  --phase3 "$PHASE3" --out "$TIMING" --pairs 8
