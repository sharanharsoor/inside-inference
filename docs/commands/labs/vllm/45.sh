phase49_chat() {
  curl -sS --max-time 60 -H 'Content-Type: application/json' \
    -D "$RUN49/$1.headers" -o "$RUN49/$1.json" \
    -w 'HTTP %{http_code}\n' --data-binary @- \
    "$BASE49/v1/chat/completions" <<JSON
{"model":"$1","messages":[{"role":"user","content":"What is 2 + 2?"}],"temperature":0,"max_tokens":32,"stream":false}
JSON
  "$PY49" -m json.tool "$RUN49/$1.json"
}

phase49_chat does-not-exist
phase49_chat lab-engine
