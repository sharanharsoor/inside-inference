embed=Vela-1.0-Encoder-307M-Embedding
uvx --from huggingface-hub==2.8.0 hf download "vllm-sr/$embed" \
  --revision 1e57cebf5a7b7fec6e6973f05bbca97c5cca4436 \
  config.json model.safetensors tokenizer.json tokenizer_config.json \
  special_tokens_map.json modules.json 1_Pooling/config.json \
  --local-dir "$ROUTING_LAB/models/$embed"
