smol=$(mktemp -d "$HOME/smol.XXXXXXXX") &&
uvx --from huggingface-hub==2.8.0 hf download HuggingFaceTB/SmolLM2-135M-Instruct \
  --revision 12fd25f77366fa6b3b4b768ec3050bf629380bac \
  config.json merges.txt model.safetensors special_tokens_map.json \
  tokenizer.json tokenizer_config.json vocab.json \
  --local-dir "$smol" &&
CPU_MODEL="$smol" PHASE54_PORT=18011 \
  sh lab/inference-learning-workbook/assets/phase-02/second_engine.sh
