export ENGINE_LAB="$HOME/Projects/learning/inference-lab/engine-lab"
export scripts="$PWD/lab/inference-learning-workbook/assets/engine-labs"
export BATCH_PORT=8010
curl -fsS http://127.0.0.1:8010/health -w 'Health HTTP %{http_code}\n'
curl -fsS http://127.0.0.1:8010/v1/models
