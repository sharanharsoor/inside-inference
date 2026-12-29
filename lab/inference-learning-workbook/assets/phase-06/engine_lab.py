"""A bounded offline and loopback SGLang experiment for one local snapshot."""
from __future__ import annotations

import argparse
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time


def settings(path, backend, enabled):
    common = dict(model_path=str(path), served_model_name="lab-engine",
                  context_length=2048, max_running_requests=4, max_total_tokens=4096,
                  chunked_prefill_size=512, mem_fraction_static=0.25, enable_cache_report=True,
                  grammar_backend="llguidance", disable_radix_cache=not enabled,
                  disable_decode_cuda_graph=True, disable_prefill_cuda_graph=True)
    if backend == "cpu":
        return dict(common, device="cpu", dtype="bfloat16",
                    attention_backend="torch_native", disable_overlap_schedule=True)
    return dict(common, mlx_enable_sampling=True)


def cli(options):
    for name, value in options.items():
        if value is False:
            continue
        yield "--" + name.replace("_", "-")
        if value is not True:
            yield str(value)


def offline(options, folder):
    import sglang as sgl
    engine = sgl.Engine(**options)
    try:
        result = engine.generate("The capital of France is",
                                 {"temperature": 0, "max_new_tokens": 16})
        meta = result["meta_info"]
        row = {"text": result["text"], "usage": {k: meta.get(k) for k in
               ("prompt_tokens", "completion_tokens", "cached_tokens", "finish_reason")}}
        if not row["text"].strip() or not meta["completion_tokens"]:
            raise RuntimeError("No generated text")
        with (folder / "offline.json").open("x") as f:
            print(json.dumps(row, indent=2), file=f)
        print(row)
    finally:
        engine.shutdown()


def wait_ready(process, port):
    deadline = time.monotonic() + 150
    while process.poll() is None and time.monotonic() < deadline:
        conn = HTTPConnection("127.0.0.1", port, timeout=3)
        try:
            conn.request("GET", "/health")
            if conn.getresponse().status == 200:
                return
        except OSError:
            pass
        finally:
            conn.close()
        time.sleep(1)
    raise RuntimeError(f"Server did not become ready. Exit status {process.poll()}")


def online(options, folder, port, control):
    from probes import probe
    with socket.socket() as check:
        check.bind(("127.0.0.1", port))
    cmd = [sys.executable, "-m", "sglang.launch_server", "--host", "127.0.0.1",
           "--port", str(port), "--enable-metrics", *cli(options)]
    with (folder / "server.log").open("x") as log:
        process = subprocess.Popen(cmd, start_new_session=True, stdout=log, stderr=log)
        try:
            wait_ready(process, port)
            probe(port, folder, "sglang", control)
        finally:
            # Only the dedicated child session created above can be signalled.
            for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGKILL):
                try:
                    os.killpg(process.pid, sig)
                except ProcessLookupError:
                    break
                try:
                    process.wait(timeout=10)
                    break
                except subprocess.TimeoutExpired:
                    continue
            process.wait(timeout=5)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--backend", choices=["cpu", "mlx"], required=True)
    p.add_argument("--mode", choices=["online", "offline", "control"], required=True)
    p.add_argument("--port", default=18016, type=int)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if not (args.model / "model.safetensors").is_file():
        p.error("Use a complete local single-file snapshot")
    args.out.mkdir(parents=True, exist_ok=False)
    if args.backend == "cpu":
        os.environ.update(TORCH_COMPILE_DISABLE="1", TORCHDYNAMO_DISABLE="1")
    os.environ.update(PHASE6_MODEL=str(args.model.resolve()), HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                      SGLANG_USE_CPU_ENGINE=str(int(args.backend == "cpu")),
                      SGLANG_USE_MLX=str(int(args.backend == "mlx")),
                      OMP_NUM_THREADS="6", PYTHONUNBUFFERED="1")
    options = settings(args.model.resolve(), args.backend, args.mode != "control")
    if args.mode == "offline":
        offline(options, args.out)
    else:
        online(options, args.out, args.port, args.mode == "control")


if __name__ == "__main__":
    main()
