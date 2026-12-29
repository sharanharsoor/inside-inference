qwen=$(mktemp -d "$HOME/qwen.XXXXXXXX") &&
uvx --from huggingface-hub==2.8.0 hf download Qwen/Qwen2.5-0.5B-Instruct \
  --revision 7ae557604adf67be50417f59c2c2f167def9a775 \
  config.json generation_config.json merges.txt model.safetensors \
  tokenizer.json tokenizer_config.json vocab.json \
  --local-dir "$qwen" &&
CPU_MODEL="$qwen" PHASE54_PORT=18010 \
  sh lab/inference-learning-workbook/assets/phase-09/serve.sh
