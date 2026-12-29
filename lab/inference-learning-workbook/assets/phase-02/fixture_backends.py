"""Learner-run routing fixtures, not language-model servers.

Backend A listens on 18001 and B on 18002. Both bind to 0.0.0.0 so the
Docker VM can reach them later. Replies and token counts are synthetic.
Importing this module performs no fixture I/O or service startup.
"""

from __future__ import annotations

import argparse
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import threading
import time


class FixtureServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, label: str, port: int, root: Path, lock: threading.Lock):
        self.label = label
        self.calls = 0
        self.root = root
        self.record_lock = lock
        super().__init__(("0.0.0.0", port), Handler)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def send_json(self, status: int, payload: dict) -> None:
        data = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        if self.path != "/health":
            self.send_json(404, {"error": {"message": "unknown fixture path"}})
            return
        with self.server.record_lock:
            count = self.server.calls
        self.send_json(200, {
            "backend": self.server.label,
            "port": self.server.server_port,
            "generation": False,
            "calls": count,
        })

    def do_POST(self) -> None:
        if self.path != "/v1/chat/completions":
            self.send_json(404, {"error": {"message": "unexpected fixture path"}})
            return
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            self.send_json(400, {"error": {"message": "invalid Content-Length"}})
            return
        if length <= 0:
            self.send_json(400, {"error": {"message": "invalid Content-Length"}})
            return
        if length > 65536:
            self.send_json(413, {"error": {"message": "fixture body too large"}})
            return
        try:
            request = json.loads(self.rfile.read(length))
        except (ValueError, TypeError):
            self.send_json(400, {"error": {"message": "invalid JSON"}})
            return
        if not isinstance(request, dict):
            self.send_json(400, {"error": {"message": "expected a JSON object"}})
            return
        if request.get("stream"):
            self.send_json(400, {"error": {"message": "fixture supports stream:false only"}})
            return
        model = request.get("model", self.server.label)
        if not isinstance(model, str) or not model.strip():
            self.send_json(400, {"error": {"message": "invalid model name"}})
            return
        with self.server.record_lock:
            self.server.calls += 1
            count = self.server.calls
            record = {
                "backend": self.server.label,
                "call": count,
                "request_sha256": hashlib.sha256(
                    json.dumps(request, sort_keys=True).encode("utf-8")
                ).hexdigest(),
                "time": time.time(),
            }
            try:
                with (self.server.root / "fixture-calls.jsonl").open("a") as stream:
                    stream.write(json.dumps(record) + "\n")
            except OSError:
                self.send_json(500, {"error": {"message": "fixture log write failed"}})
                return
        self.send_json(200, {
            "id": f"chatcmpl-{self.server.label}-{count}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model,
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": f"{self.server.label} synthetic response #{count}",
                },
                "finish_reason": "stop",
            }],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        })


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lab", required=True, type=Path, help="Existing lab workspace")
    args = parser.parse_args(argv)
    root = args.lab.expanduser().resolve()
    if not root.is_dir():
        print("Create the lab workspace before starting the fixtures.", file=sys.stderr)
        return 2
    lock = threading.Lock()
    servers: list[FixtureServer] = []
    started: list[FixtureServer] = []
    binding_port = None
    try:
        for label, port in (("A", 18001), ("B", 18002)):
            binding_port = port
            servers.append(FixtureServer(label, port, root, lock))
        for server in servers:
            threading.Thread(target=server.serve_forever, daemon=True).start()
            started.append(server)
            print(f"Fixture {server.label}: port {server.server_port}", flush=True)
        print("Synthetic replies only; no model generation. Stop with Control-C.", flush=True)
        print("POST call log:", root / "fixture-calls.jsonl", flush=True)
        threading.Event().wait()
    except KeyboardInterrupt:
        pass
    except OSError as error:
        print(f"Could not bind fixture port {binding_port}: {error}", file=sys.stderr)
        return 1
    finally:
        for server in started:
            server.shutdown()
        for server in servers:
            server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
