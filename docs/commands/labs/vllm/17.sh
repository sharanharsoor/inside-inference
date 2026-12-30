export ENGINE_LAB="$HOME/Projects/learning/inference-lab/engine-lab"
export VLLM_PYTHON="$ENGINE_LAB/.venv-metal313/bin/python"
lsof -nP -iTCP:8010 -sTCP:LISTEN
