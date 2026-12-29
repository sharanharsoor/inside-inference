cat "$RUN49/cancellation/summary.json"
cat "$RUN49/cancellation/disconnect.json"
"$PY49" -m json.tool "$RUN49/cancellation/recovery.json"
