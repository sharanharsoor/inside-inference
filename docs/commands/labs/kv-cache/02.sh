export RUN49="$ENGINE_LAB/evidence/phase49-QlmPHi"
grep -E 'Setting kv cache block size|Shared attention cache|Iteration\(2848\)' \
  "$ENGINE_LAB/evidence/phase48-512.log"
"$VLLM_PYTHON" "$WORKBOOK/assets/engine-labs/kv_footprint.py" \
  --lab "$ENGINE_LAB" --run "$RUN49" --positions 38 48 49 64 65 80
