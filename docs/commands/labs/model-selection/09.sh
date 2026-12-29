cat > "$PHASE2/probe_routes.py" <<'PY'
import json
import os
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

root = Path(os.environ["PHASE2"])
variant = os.environ.get("ROUTING_VARIANT", "routing")
call_log = root / "fixture-calls.jsonl"
def call_count():
    return len(call_log.read_text().splitlines()) if call_log.exists() else 0
cases = [
    ("billing", "auto", [{"role": "user", "content": "A billing question about invoice 7"}]),
    ("fallback", "auto", [{"role": "user", "content": "Hello there"}]),
    ("negated-marker", "auto", [{"role": "user", "content": "This is not about billing"}]),
    ("repeat-1", "auto", [{"role": "user", "content": "Explain invoice 42"}]),
    ("repeat-2", "auto", [{"role": "user", "content": "Explain invoice 42"}]),
    ("paraphrase", "auto", [{"role": "user", "content": "Describe invoice 42"}]),
    ("negation", "auto", [{"role": "user", "content": "Do not explain invoice 42"}]),
    ("changed-context", "auto", [{"role": "system", "content": "Use account B only"},
                                {"role": "user", "content": "Explain invoice 42"}]),
    ("explicit-model", "fixture-b", [{"role": "user", "content": "Explain invoice 42"}]),
]
records = []
for label, model, messages in cases:
    body = {"model": model, "messages": messages, "stream": False,
            "temperature": 0, "max_tokens": 32}
    request = Request("http://127.0.0.1:18899/v1/chat/completions",
                      data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    calls_before = call_count()
    start = time.perf_counter()
    try:
        with urlopen(request, timeout=30) as response:
            record = {"case": label, "status": response.status,
                      "headers": {k: v for k, v in response.headers.items() if k.lower().startswith("x-vsr-")},
                      "body": json.load(response), "elapsed_s": time.perf_counter() - start}
    except HTTPError as error:
        raise SystemExit(f"STOP: {label} HTTP {error.code}: {error.read().decode()}")
    record["fixture_post_delta"] = call_count() - calls_before
    records.append(record)
    print(label, record["body"]["choices"][0]["message"]["content"],
          "backend calls:", record["fixture_post_delta"], record["headers"])
destination = root / "evidence" / f"{variant}-{time.time_ns()}.json"
destination.write_text(json.dumps(records, indent=2))
print("Saved:", destination)
PY
export ROUTING_VARIANT=routing
"$SR_PY" "$PHASE2/probe_routes.py"
docker logs --tail 500 sr-routing-vllm-sr-router-container 2>&1 \
  | grep -F '"routing_decision"' | tail -n 12
