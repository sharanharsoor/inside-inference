curl --silent --show-error --include --max-time 15 \
  -H 'Content-Type: application/json' \
  --data '{"model":"auto","messages":[{"role":"user","content":"fixture network test"}],"stream":false,"max_tokens":32}' \
  http://127.0.0.1:8899/v1/chat/completions
