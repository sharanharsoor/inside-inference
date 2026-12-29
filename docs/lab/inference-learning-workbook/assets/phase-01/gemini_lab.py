"""Learner-run Gemini probe and pinned Semantic Router launcher.

This file contains no credential. Reading or compiling it does not contact a
service. Each subcommand is an explicit learner action. `serve` probes the exact
key/model pair once before passing that key to the CLI child environment.
"""

from __future__ import annotations

import argparse
import datetime as dt
import getpass
import json
import os
from pathlib import Path
import sys
import urllib.error
import urllib.request


ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"


def credential() -> str:
    key = os.environ.get("GOOGLE_API_KEY", "").strip()
    source = os.environ.get("SR_GEMINI_ENV_FILE", "").strip()
    if not key and source:
        try:
            from dotenv import dotenv_values
        except ImportError:
            raise SystemExit(
                "Optional file loading requires python-dotenv in this lab venv. "
                "Install it using the command in Phase 1 section 1.2, or unset "
                "SR_GEMINI_ENV_FILE to use hidden key input. "
                "No Gemini probe or container startup was attempted."
            )
        key = str(dotenv_values(source, interpolate=False).get("GOOGLE_API_KEY") or "").strip()
    if not key:
        key = getpass.getpass("Gemini API key (hidden input, not saved): ").strip()
    if not key:
        raise SystemExit("No key supplied. Nothing was started.")
    return key


def probe(key: str, model: str, lab: Path) -> None:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": "Reply with exactly: SR backend connected."}],
        "stream": False,
        "reasoning_effort": "none",
        "max_tokens": 128,
    }
    request = urllib.request.Request(
        ENDPOINT,
        data=json.dumps(payload).encode(),
        headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
        method="POST",
    )
    directory = lab / "evidence" / "phase-01"
    directory.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    destination = directory / ("gemini-direct-" + stamp + ".json")
    try:
        with urllib.request.urlopen(request, timeout=90) as response:
            status = response.status
            body = response.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as error:
        body = error.read().decode("utf-8", errors="replace").replace(key, "[redacted]")
        destination.write_text(body, encoding="utf-8")
        raise SystemExit(f"Gemini HTTP {error.code}. Saved redacted body: {destination}. Router not started.")
    except (urllib.error.URLError, TimeoutError) as error:
        raise SystemExit(f"Gemini transport failure ({type(error).__name__}). Router not started.")
    destination.write_text(body.replace(key, "[redacted]"), encoding="utf-8")
    try:
        result = json.loads(body)
        answer = result["choices"][0]["message"]["content"]
    except (json.JSONDecodeError, KeyError, IndexError, TypeError):
        raise SystemExit(f"HTTP {status}, but no usable chat answer. Inspect: {destination}")
    if not isinstance(answer, str) or not answer.strip():
        raise SystemExit(f"HTTP {status}, but answer content is empty. Inspect: {destination}")
    print(f"Direct Gemini HTTP {status}; requested model: {model}; returned model: {result.get('model')}")
    print("Answer:", answer.replace(key, "[redacted]"))
    print("Usage:", json.dumps(result.get("usage", {})))
    print("Evidence:", destination)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["probe", "serve"])
    parser.add_argument("--lab", type=Path, default=Path(os.environ.get("SR_LAB_DIR", str(Path.home() / "Projects/learning/inference-lab/sr-from-scratch"))))
    parser.add_argument("--config", default="config.flashlite.yaml")
    parser.add_argument("--model", default="gemini-2.5-flash-lite")
    parser.add_argument("--dashboard", action="store_true", help="Enable normal mode, including Dashboard AND observability.")
    args = parser.parse_args()
    lab = args.lab.expanduser().resolve()
    if not lab.is_dir():
        raise SystemExit(f"Lab directory does not exist: {lab}")
    config = (lab / args.config).resolve()
    cli = lab / ".venv/bin/vllm-sr"
    if args.action == "serve" and (not config.is_file() or not cli.is_file()):
        raise SystemExit("Create/validate the configuration and CLI venv first. Nothing started.")
    model = args.model
    if args.action == "serve":
        import yaml
        document = yaml.safe_load(config.read_text()) or {}
        providers = document.get("providers") or {}
        alias = (providers.get("defaults") or {}).get("model")
        models = providers.get("models", [])
        if len(models) != 1:
            raise SystemExit("This launcher supports the single-model Gemini phase only.")
        selected = next((item for item in models if item.get("name") == alias), None)
        if not selected or len(selected.get("backend_refs", [])) != 1:
            raise SystemExit("This launcher expects one default Gemini model and one backend reference.")
        backend = selected["backend_refs"][0]
        if (selected.get("api_format") != "openai"
                or backend.get("provider") != "gemini"
                or backend.get("base_url", "").rstrip("/") != ENDPOINT.rsplit("/chat/completions", 1)[0]
                or backend.get("api_key_env") != "GOOGLE_API_KEY"):
            raise SystemExit("Configured provider endpoint/auth reference differs from this Gemini launcher. Nothing started.")
        model = selected.get("provider_model_id")
        if not isinstance(model, str) or not model:
            raise SystemExit("The selected Gemini model needs an explicit provider_model_id.")
    key = credential()
    probe(key, model, lab)
    if args.action == "probe":
        return
    environment = os.environ.copy()
    environment["GOOGLE_API_KEY"] = key
    environment["VLLM_SR_STACK_NAME"] = "sr-learning"
    environment["VLLM_SR_PORT_OFFSET"] = "0"
    environment["VLLM_SR_STATE_ROOT_DIR"] = str(lab)
    environment["VLLM_SR_ENVOY_LOG_LEVEL"] = "info"
    command = [
        str(cli), "serve", "--config", str(config), "--replace-active-config",
        "--target", "docker", "--runtime", "docker",
        "--router-image", "ghcr.io/vllm-project/semantic-router/vllm-sr:v0.4.0",
        "--envoy-image", "envoyproxy/envoy:v1.35.3",
        "--dashboard-image", "ghcr.io/vllm-project/semantic-router/dashboard:v0.4.0",
        "--image-pull-policy", "ifnotpresent",
    ]
    if not args.dashboard:
        command.append("--minimal")
    print("Starting selected learning stack from", config, flush=True)
    print("Normal mode includes observability." if args.dashboard else "Minimal mode; configured storage can still start.", flush=True)
    os.chdir(lab)
    os.execve(str(cli), command, environment)


if __name__ == "__main__":
    main()
