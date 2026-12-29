curl --include --silent --show-error --max-time 90 \
  -H 'Content-Type: application/json' \
  --data '{"model":"auto","messages":[{"role":"user","content":"For y = x squared, what is its instantaneous rate of change at x = 3?"}],"stream":false,"max_tokens":32}' \
  http://127.0.0.1:18899/v1/chat/completions
