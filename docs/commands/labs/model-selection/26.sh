curl --include --silent --show-error --max-time 90 \
  -H 'Content-Type: application/json' \
  --data '{"model":"auto","messages":[{"role":"user","content":"A loop keeps executing even though I expect it to finish. How should I investigate the stopping condition?"}],"stream":false,"max_tokens":32}' \
  http://127.0.0.1:18899/v1/chat/completions
