orders=$(mktemp -d "${SR_LAB_DIR:?Use the Chapter 0 shell}/orders.XXXXXXXX") &&
gateway=http://127.0.0.1:8899 &&
curl --fail --silent --show-error --max-time 90 \
  -H 'Content-Type: application/json' \
  --output "$orders/a.json" --write-out 'HTTP %{http_code}\n' \
  --data-binary @- "$gateway/v1/responses" <<'JSON'
{
  "model": "auto",
  "input": "Remember for this conversation: my order number is ORD-42. Reply only: Noted.",
  "store": true,
  "stream": false,
  "max_output_tokens": 128,
  "reasoning": {"effort": "none"}
}
JSON
