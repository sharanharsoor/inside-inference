"""Deterministic lab HTTP fixture. It does not run a language model.

The explicit bind address is needed for container-to-host access on some Mac
Docker runtimes. Use synthetic prompts and stop this learner-owned process when
finished. Supports only the small nonstreaming Chat Completions fixture lab.
"""

import argparse
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_GET(self):
        self.send_json(200, {"status": "fixture-ready", "generation": False})

    def send_json(self, status, payload):
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if self.path not in ("/v1/chat/completions", "/chat/completions"):
            self.send_json(404, {"error": {"message": "Fixture supports Chat Completions only."}})
            return
        try:
            payload = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
        except (ValueError, json.JSONDecodeError):
            self.send_json(400, {"error": {"message": "Invalid JSON."}})
            return
        if payload.get("stream"):
            self.send_json(400, {"error": {"message": "This fixture is nonstreaming only."}})
            return
        self.send_json(200, {
            "id": "chatcmpl-fixture-" + str(time.time_ns()),
            "object": "chat.completion", "created": int(time.time()),
            "model": payload.get("model", "fixture-lab"),
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "FIXTURE: network path connected."}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=18000)
    args = parser.parse_args()
    print(f"Deterministic fixture on {args.host}:{args.port}; no model generation", flush=True)
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()
