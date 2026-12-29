curl --include --silent --show-error --max-time 90 \
  -H 'Content-Type: application/json' \
  --data '{"model":"auto","messages":[{"role":"user","content":"Find the derivative of x squared with respect to x."}],"stream":false,"max_tokens":32}' \
  http://127.0.0.1:18899/v1/chat/completions

curl --include --silent --show-error --max-time 90 \
  -H 'Content-Type: application/json' \
  --data '{"model":"auto","messages":[{"role":"user","content":"Who was the first emperor of the Roman Empire?"}],"stream":false,"max_tokens":32}' \
  http://127.0.0.1:18899/v1/chat/completions
