export ENGINE_LAB="$HOME/Projects/learning/inference-lab/engine-lab"
export WORKBOOK="$HOME/inference-learning-workbook"
export PY49="$ENGINE_LAB/.venv-metal313/bin/python"
export BASE49="http://127.0.0.1:8010"
export RUN49="$(mktemp -d "$ENGINE_LAB/evidence/phase49-XXXXXX")"
echo "$RUN49"
curl -fsS --max-time 10 -o /dev/null -w 'Health HTTP %{http_code}\n' "$BASE49/health"
curl -fsS --max-time 10 "$BASE49/v1/models" | "$PY49" -m json.tool
