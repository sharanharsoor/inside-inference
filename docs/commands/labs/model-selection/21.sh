curl --include --silent --show-error --max-time 90 \
  -H 'Content-Type: application/json' \
  --data '{"model":"auto","messages":[{"role":"user","content":"Explain how a hash table handles collisions and why lookup is often O(1)."}],"stream":false,"max_tokens":32}' \
  http://127.0.0.1:18899/v1/chat/completions

curl --include --silent --show-error --max-time 90 \
  -H 'Content-Type: application/json' \
  --data '{"model":"auto","messages":[{"role":"user","content":"Find the derivative of x squared with respect to x."}],"stream":false,"max_tokens":32}' \
  http://127.0.0.1:18899/v1/chat/completions
