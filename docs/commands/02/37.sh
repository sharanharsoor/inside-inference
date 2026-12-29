domain=Vela-1.0-Encoder-307M-Domain
uvx --from huggingface-hub==2.8.0 hf download "vllm-sr/$domain" \
  config.json tokenizer.json category_mapping.json model.safetensors \
  --revision f6354f54adcf38770f635ad903be2b00577f6c11 \
  --local-dir "$ROUTING_LAB/models/$domain" &&
python3 -m json.tool "$ROUTING_LAB/models/$domain/category_mapping.json"
