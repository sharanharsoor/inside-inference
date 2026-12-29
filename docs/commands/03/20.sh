"$py" -B "$scripts/greedy_decode.py" --lab "$PHASE3" --max-new-tokens 100
"$py" -B "$scripts/compare_kv_decode.py" --lab "$PHASE3" --max-new-tokens 12
"$py" -B "$scripts/inspect_qkv.py" --lab "$PHASE3"
"$py" -B tools/attention_probe.py run --lab "$PHASE3" \
  --output "$PHASE3/evidence/attention.json"
