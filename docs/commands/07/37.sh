"$py" -B "$LAB7/kv_precision.py" --phase3 "$PHASE3" --out "$RUN7"
python3 -B - "$RUN7/kv-precision.json" <<'PY'
from pathlib import Path
import json, sys
for row in json.loads(Path(sys.argv[1]).read_text())["quality_warmups"]["float32"]:
    print(row["object"], row["expected"], repr(row["generated_text"]))
PY
