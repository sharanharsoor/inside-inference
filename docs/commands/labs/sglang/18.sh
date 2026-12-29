export BOOK="$PWD"
export TOOLS6="$BOOK/assets/phase-06"
export S6="$HOME/Projects/learning/inference-lab/sglang-v101"
export SG="$S6/.venv/bin/python"
export R6="$S6/results"
export PHASE6_MODEL="$S6/qwen05"
curl --fail --silent --show-error --max-time 10 http://127.0.0.1:18010/health
"$SG" -B "$TOOLS6/probes.py" --engine vllm --port 18010 --out "$R6/vllm"
"$SG" -B "$TOOLS6/review.py" --replay "$R6/radix-replay.json" \
  --online "$R6/online" --control "$R6/control" --vllm "$R6/vllm" \
  --output "$R6/comparison.json"
