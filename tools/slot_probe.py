"""Chapter 4. Replay two saved runs, or change one scheduling limit on a private CPU server."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from contextlib import closing, contextmanager
from http.client import HTTPException
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "lab/inference-learning-workbook/assets/engine-labs"))
import continuous_batching as batching

IMAGE = "vllm/vllm-openai-cpu:v0.35.0"
WEIGHT = "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe"
QUESTION = "Explain a queue in two sentences."


def docker(*args):
    return subprocess.check_output(["docker", *args], text=True).strip()


@contextmanager
def server(model, slots, log, *, reuse=False, pool_bytes=268435456):
    """Ask Docker for an unused loopback port. Stop only the container we start."""
    cmd = [
        "run",
        "-d",
        "--rm",
        "-p",
        "127.0.0.1::8000",
        "--shm-size",
        "1g",
        "--memory",
        "7g",
        "-e",
        "HF_HUB_OFFLINE=1",
        "-e",
        "VLLM_NO_USAGE_STATS=1",
        "-e",
        "OMP_NUM_THREADS=6",
        "-e",
        "VLLM_CPU_OMP_THREADS_BIND=0-5",
        "-v",
        f"{model}:/model:ro",
        IMAGE,
        "/model",
        "--host",
        "0.0.0.0",
        "--port",
        "8000",
        "--served-model-name",
        batching.MODEL,
        "--max-model-len",
        "2048",
        "--max-num-seqs",
        str(slots),
        "--max-num-batched-tokens",
        "512",
        "--kv-cache-memory-bytes",
        str(pool_bytes),
        "--block-size",
        "32",
        "--dtype",
        "bfloat16",
        "--enable-chunked-prefill",
        "--enable-logging-iteration-details",
        "--enable-prompt-tokens-details",
        "--enable-per-request-metrics",
        "--enforce-eager",
        "--enable-prefix-caching" if reuse else "--disable-prefix-caching",
    ]
    cid = docker(*cmd)
    print(f"Starting {cid[:12]} with {slots} slot(s). Log in {log}", flush=True)
    tail = None
    try:
        with log.open("xb") as handle:
            tail = subprocess.Popen(
                ["docker", "logs", "-f", cid], stdout=handle, stderr=subprocess.STDOUT
            )
        port = docker("port", cid, "8000/tcp").split(":")[-1]
        os.environ["BATCH_PORT"] = str(int(port))
        print(f"Local API at http://127.0.0.1:{port}", flush=True)
        for _ in range(240):
            if tail.poll() is not None:
                raise RuntimeError(f"Container stopped before readiness. Check {log}")
            try:
                batching.check_server()
                break
            except (OSError, HTTPException, RuntimeError):
                time.sleep(1)
        else:
            raise TimeoutError(f"Startup timed out. Check {log}")
        yield docker("inspect", "--format", "{{.Image}}", cid)
    finally:
        subprocess.run(
            ["docker", "stop", "-t", "15", cid], stdout=subprocess.DEVNULL, check=False
        )
        if tail is not None:
            tail.wait(timeout=20)


def warmup():
    with closing(batching.local_connection()) as conn:
        data = {
            "model": batching.MODEL,
            "messages": [{"role": "user", "content": QUESTION}],
            "temperature": 0,
            "stream": False,
            "max_tokens": 96,
        }
        conn.request(
            "POST",
            "/v1/chat/completions",
            json.dumps(data),
            {"Content-Type": "application/json"},
        )
        reply = conn.getresponse()
        body = json.loads(reply.read())
        if reply.status != 200:
            raise RuntimeError(f"HTTP {reply.status} during warm-up")
        choice = body["choices"][0]
        return {
            "status": reply.status,
            "model": body["model"],
            "question": QUESTION,
            "answer": choice["message"]["content"],
            "finish": choice["finish_reason"],
            "usage": body["usage"],
        }


def collect(log, offset, tokens):
    for _ in range(50):
        rows = batching.read_steps(log, offset)
        # Each of these short prompts completes in one prefill and emits one token.
        if sum(r["prefills"] + r["decode_positions"] for r in rows) == tokens:
            return rows
        time.sleep(0.1)
    raise RuntimeError(f"Incomplete iteration trace. See {log}")


def check_weights(model):
    digest = hashlib.sha256()
    with (model / "model.safetensors").open("rb") as weights:
        for part in iter(lambda: weights.read(1024 * 1024), b""):
            digest.update(part)
    if digest.hexdigest() != WEIGHT:
        raise ValueError("Expected the pinned BF16 Qwen2.5-0.5B-Instruct weights")


def run(model, folder):
    check_weights(model)
    folder.mkdir(parents=True, exist_ok=False)
    for slots in (1, 4):
        log = folder / f"server-{slots}.log"
        with server(model.resolve(), slots, log) as image_id:
            intro = warmup()
            collect(log, 0, intro["usage"]["completion_tokens"])
            trials = []
            for _ in range(3):
                offset = log.stat().st_size
                clients = batching.stagger()
                rows = collect(log, offset, 280)
                trials.append({"client_ms": clients, "engine_steps": rows})
            result = {
                "slots": slots,
                "image": IMAGE,
                "image_id": image_id,
                "weights": WEIGHT,
                "warmup": intro,
                "trials": trials,
            }
            with (folder / f"slots-{slots}.json").open("x") as out:
                json.dump(result, out, indent=2)
                out.write("\n")
    read(folder)


def read(folder):
    print("slots  trial  steps  mixed  dual  B first ms  B ends before A")
    for slots in (1, 4):
        result = json.loads((folder / f"slots-{slots}.json").read_text())
        if result["slots"] != slots or len(result["trials"]) != 3:
            raise ValueError("Wrong run or missing trials")
        for i, trial in enumerate(result["trials"], 1):
            a, b = trial["client_ms"]
            rows = trial["engine_steps"]
            if (a["completion_tokens"], b["completion_tokens"]) != (256, 24) or not (
                a["first_text"] <= b["sent"] < a["finished"]
                and sum(r["prefills"] for r in rows) == 2
                and sum(r["decode_positions"] for r in rows) == 278
                and all(r["step"] == rows[0]["step"] + j for j, r in enumerate(rows))
            ):
                raise ValueError("Check the trial's lengths, overlaps and step numbers")
            mixed = sum(bool(r["prefills"] and r["decodes"]) for r in rows)
            dual = sum(r["decodes"] == 2 for r in rows)
            first = b["first_text"] - b["sent"]
            earlier = "yes" if b["finished"] < a["finished"] else "no"
            print(
                f"{slots:5}  {i:5}  {len(rows):5}  {mixed:5}  {dual:4}  {first:10.1f}  {earlier}"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("read").add_argument("folder", type=Path)
    live = commands.add_parser("run")
    live.add_argument("--model", type=Path, required=True)
    live.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "read":
        read(args.folder)
    else:
        run(args.model, args.out)
