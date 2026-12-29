python3 - "$RUN7/kv-precision.json" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
for name, rows in r["quality_warmups"].items():
    print(name)
    for row in rows:
        print(row["object"], row["expected"], repr(row["generated_text"]),
              "same IDs", row["same_ids_as_fp32"], "exact", row["exact_color"],
              "first-step TV", round(row["first_distribution_tv"], 6))
PY
