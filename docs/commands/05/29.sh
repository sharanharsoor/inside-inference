export timed="$(mktemp -d)"
HF_HUB_OFFLINE=1 "$PHASE3/.venv/bin/python" -B "$transfer/transfer_benchmark.py" \
  --phase3 "$PHASE3" --out "$timed" --pairs 8
printf 'Paired trials in %s\n' "$timed"
