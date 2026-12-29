"$ENGINE_LAB/.venv-metal313/bin/vllm" serve --help=all \
  > "$ENGINE_LAB/evidence/metal-serve-help-all.txt"
grep -E -- '--max-model-len|--max-num-seqs|--max-num-batched-tokens|--kv-cache-memory-bytes|--enable-prefix-caching' \
  "$ENGINE_LAB/evidence/metal-serve-help-all.txt"
lsof -nP -iTCP:8010 -sTCP:LISTEN
