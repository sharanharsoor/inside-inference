"""Six bounded synthetic clients run inside one bridge Pod."""
from concurrent.futures import ThreadPoolExecutor
import json
import sys
from threading import Lock
import time
import urllib.request

start = time.monotonic()
window = float(sys.argv[1])
lock = Lock()


def client(index):
    n = 0
    while time.monotonic() - start < window and n < 60:
        n += 1
        rid = f"c{index}r{n}"
        prompt = "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen " + rid
        data = json.dumps(dict(model="phase8-synthetic-workbook-only", prompt=prompt, max_tokens=32)).encode()
        request = urllib.request.Request("http://replica:8000/v1/completions", data=data,
                                         headers={"Content-Type":"application/json", "X-Request-Id":rid})
        sent = time.monotonic()
        row = dict(id=rid, send_s=round(sent-start, 3))
        try:
            with urllib.request.urlopen(request, timeout=8) as response:
                body = json.load(response)
                row.update(status=response.status, pod=response.headers["X-Inference-Pod"],
                           id_match=rid == response.headers["X-Request-Id"],
                           echo=body["choices"][0]["text"] == prompt)
        except Exception as exc:
            row.update(status=0, error=type(exc).__name__)
        end = time.monotonic()
        row.update(receive_s=round(end-start,3), elapsed_ms=round((end-sent)*1000,2))
        with lock:
            print(json.dumps(row), flush=True)
        if row["status"] == 0:
            time.sleep(.5)


with ThreadPoolExecutor(max_workers=6) as pool:
    list(pool.map(client, range(6)))
