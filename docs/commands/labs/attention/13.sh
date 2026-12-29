"$PHASE3/.venv/bin/python" - <<'PY'
import json
import os
from pathlib import Path
receipt = json.loads((Path(os.environ["PHASE3"]) / "evidence" / "prefill-decode-timing.json").read_text())
for row in receipt["trials"]:
    if row["repetition"] == 0:
        times = row["ready_times_ms"]
        print(f'Input {row["prompt_tokens"]}, output {row["output_tokens"]}')
        print("First token ready at", round(times[0], 3), "milliseconds")
        print("First five later intervals in ms:", [round(b-a, 3) for a, b in zip(times, times[1:])][:5])
        print("Total local milliseconds:", round(row["total_local_ms"], 3))
PY
