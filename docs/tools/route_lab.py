"""Start or switch only the disposable Chapter 2 stack. Python 3.9+, no model APIs."""

import argparse
import json
import os
import socket
import subprocess
import sys
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT / "lab/inference-learning-workbook/assets/phase-02"
OLD = ROOT / "lab/inference-results/phase02"
NEW = ROOT / "examples/routing"
CONFIG = {
    **{mode: OLD / f"{mode}.yaml" for mode in ["off", "exact", "semantic", "relaxed"]},
    "strict": NEW / "strict.yaml",
    "selective": NEW / "selective.yaml",
    "subject": LAB / "config.domain.yaml",
    "math": LAB / "config.domain.math.yaml",
    "tutors": LAB / "two-real.yaml",
}
STACK = "book-route"
ROUTER = STACK + "-vllm-sr-router-container"
ENVOY = STACK + "-vllm-sr-envoy-container"


def require(test, reason):
    if not test:
        raise SystemExit(reason)


def run(*args):
    return subprocess.check_output(args, text=True, timeout=30).strip()


def inventory():
    listing = run(
        "docker",
        "ps",
        "-a",
        "--no-trunc",
        "--filter",
        f"name={STACK}",
        "--format",
        "{{.Names}} {{.ID}}",
    )
    return dict(line.split() for line in listing.splitlines())


def check_ports(*ports):
    for port in ports:
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind(("127.0.0.1", port))
            except OSError:
                raise SystemExit(f"Port {port} in use. Leave other services running.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["check", *CONFIG, "stop"])
    mode = parser.parse_args().mode
    os.umask(0o077)
    directory = Path(os.environ["ROUTING_LAB"]).resolve(strict=True)
    require(
        Path.home().resolve() in directory.parents
        and directory.stat().st_uid == os.getuid()
        and not directory.stat().st_mode & 0o077,
        "Use a private mktemp directory under HOME.",
    )
    cli = Path(os.environ["SR_CLI"])
    require(
        cli.is_absolute() and cli.is_file(), "Set SR_CLI to an absolute vllm-sr path."
    )
    os.chdir(directory)
    for k in list(os.environ):
        if k.startswith("VLLM_SR_"):
            del os.environ[k]
    os.environ.update(
        VLLM_SR_STACK_NAME=STACK,
        VLLM_SR_PORT_OFFSET="300",
        VLLM_SR_STATE_ROOT_DIR=str(directory),
        XDG_STATE_HOME=str(directory / "state"),
        XDG_CACHE_HOME=str(directory / "cache"),
        NO_PROXY="localhost,127.0.0.1",
        no_proxy="localhost,127.0.0.1",
    )
    endpoint = os.environ.get("DOCKER_HOST")
    if not endpoint or os.environ.get("DOCKER_CONTEXT"):
        endpoint = run(
            "docker", "context", "inspect", "--format", "{{.Endpoints.docker.Host}}"
        )
    require(endpoint.startswith("unix://"), "Use a local Docker socket.")
    engine = run("docker", "info", "--format", "{{.ID}}")
    require(
        engine and run(cli, "--version") == "vllm-sr version: 0.4.0",
        "Check Docker and CLI v0.4.0.",
    )
    record = directory / "lab-state.json"
    current = inventory()
    if record.exists():
        saved = json.loads(record.read_text())
        require(
            (saved["engine"], saved["containers"]) == (engine, current)
            and current
            and set(current) <= {ROUTER, ENVOY},
            "Docker state changed. Inspect before continuing.",
        )
    else:
        require(
            mode != "stop"
            and not current
            and all(p.name == "models" for p in directory.iterdir()),
            "Start from a fresh directory and an unused book-route stack name.",
        )
        for kind in ("network", "volume"):
            require(
                not run(
                    "docker",
                    kind,
                    "ls",
                    "--filter",
                    f"name={STACK}",
                    "--format",
                    "{{.Name}}",
                ),
                f"Existing {STACK} {kind}. Leave it intact.",
            )
        check_ports(8380, 9199, 50351, 9490, 6679)
    if mode != "stop":
        check_ports(18001, 18002)
    if mode == "check":
        print("Local engine, CLI and ports checked.")
        return
    if mode == "stop":
        subprocess.run(
            [cli, "stop", "--runtime", "docker", "--target", "docker"], check=True
        )
        require(not inventory(), "Inspect remaining book-route containers.")
        print("No book-route containers remain. Keep the working folder private.")
        return
    if mode in ("math", "subject", "tutors"):
        folder = directory / "models/Vela-1.0-Encoder-307M-Domain"
        require(
            all(
                (folder / f).is_file()
                for f in [
                    "model.safetensors",
                    "config.json",
                    "category_mapping.json",
                    "tokenizer.json",
                ]
            ),
            "Copy the pinned domain model before starting. See Lab 2.",
        )
    target = directory / f"{mode}.yaml"
    target.write_bytes(CONFIG[mode].read_bytes())
    subprocess.run([cli, "config", "validate", "--config", target], check=True)
    command = [
        cli,
        "serve",
        "--config",
        target,
        "--replace-active-config",
        "--target",
        "docker",
        "--runtime",
        "docker",
        "--minimal",
        "--router-image",
        "ghcr.io/vllm-project/semantic-router/vllm-sr:v0.4.0",
        "--envoy-image",
        "envoyproxy/envoy:v1.35.3",
        "--image-pull-policy",
        "ifnotpresent",
    ]
    try:
        subprocess.run(command, check=True)
    finally:
        after = inventory()
        if after and set(after) <= {ROUTER, ENVOY}:
            record.write_text(json.dumps({"engine": engine, "containers": after}))
    require(
        set(after) == {ROUTER, ENVOY} and current.get(ROUTER) != after[ROUTER],
        "Expected a fresh router. Do not compare a warm run.",
    )
    with urlopen("http://127.0.0.1:8380/health", timeout=10) as r:
        require(
            r.status == 200 and json.load(r)["status"] == "healthy",
            "Management health check failed.",
        )
    print(
        f"Fresh {mode} router. Management on 8380 answered. Send a chat to 9199 next."
    )


if __name__ == "__main__":
    try:
        main()
    except KeyError as e:
        sys.exit(f"Missing setting {e}. Check the chapter setup.")
