export PREFIX_DEMO="$WORKBOOK/assets/engine-labs/prefix_blocks.py"
export PREFIX_RESULTS="$ENGINE_LAB/evidence/kv/toy-prefix-blocks.jsonl"
cat "$PREFIX_DEMO"
"$VLLM_PYTHON" "$PREFIX_DEMO" > "$PREFIX_RESULTS" &&
"$VLLM_PYTHON" - "$PREFIX_RESULTS" <<'PY'
import json, sys
print(f"{'Case':26} {'Reused':>7} {'New':>4} {'Resident':>9} {'Evicted':>8}")
with open(sys.argv[1]) as rows:
    for row in rows:
        r = json.loads(row)
        print(f"{r['case']:26} {r['reused_prefix_tokens_in_toy']:7} "
              f"{r['unreused_tokens_in_toy']:4} {r['resident_blocks']:9} "
              f"{r['evicted_blocks_this_request']:8}")
PY
