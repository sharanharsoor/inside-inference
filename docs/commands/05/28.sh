export handoff="$(mktemp -d)"
export transfer="$PWD/lab/inference-learning-workbook/assets/phase-05"
HF_HUB_OFFLINE=1 "$PHASE3/.venv/bin/python" -B "$transfer/transfer.py" \
  --phase3 "$PHASE3" --out "$handoff"
printf 'Handoff report in %s\n' "$handoff"
