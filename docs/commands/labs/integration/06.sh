export WORKBOOK_DIR=$HOME/inference-learning-workbook
export LEARN_ROOT="$HOME/Projects/learning/inference-lab"
export PHASE9="$LEARN_ROOT/phase-09"
export SR_CLI="$LEARN_ROOT/sr-from-scratch/.venv/bin/vllm-sr"
mkdir -p "$PHASE9/evidence" "$PHASE9/router"
"$SR_CLI" --version
curl --fail --silent --show-error --max-time 10 http://127.0.0.1:8010/v1/models \
  > "$PHASE9/evidence/engine-models.json"
python3 -m json.tool "$PHASE9/evidence/engine-models.json"
