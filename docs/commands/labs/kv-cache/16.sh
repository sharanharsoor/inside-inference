curl -fsS http://127.0.0.1:18010/health
"$LAB_PY" -B "$TOOLS/prefix_compare.py" --pair "$PAIR" off
