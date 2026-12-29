uv pip install --python "$py" tokenizers==0.23.3 jinja2==3.1.6
"$py" -B "$scripts/model_snapshot.py" \
  --repo mlx-community/Qwen2.5-0.5B-Instruct-4bit \
  --revision a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3 \
  --output "$RUN/metal-tokens" --manifest "$RUN/mlx.json"
"$py" -B tools/prompt_positions.py template \
  --model "$RUN/metal-tokens" --trace "$RUN/positions/positions.json"
