"$py" -B tools/prompt_positions.py run \
  --model "$RUN/qwen" --out "$RUN/positions"
"$py" -B tools/prompt_positions.py read "$RUN/positions/positions.json"
