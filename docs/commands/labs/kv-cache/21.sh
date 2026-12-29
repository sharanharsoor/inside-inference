for i in 00 01 02 03 04 05 06 07 08 09 10 11; do
  if ! python3 "$WORKBOOK/assets/engine-labs/http_probe.py" --mode completion \
    --prompt-file "$ENGINE_LAB/evidence/kv/pressure-$i.txt" --max-tokens 8 \
    --label "pressure-$i" --output "$ENGINE_LAB/evidence/kv/pressure-$i.jsonl"; then break; fi
done
