python3 "$WORKBOOK/assets/engine-labs/http_probe.py" \
  --base-url http://127.0.0.1:8010 --model lab-engine \
  --prompt 'Explain a queue in two sentences.' --max-tokens 48 \
  --label vllm-metal-first --output "$ENGINE_LAB/evidence/vllm-first.jsonl"
