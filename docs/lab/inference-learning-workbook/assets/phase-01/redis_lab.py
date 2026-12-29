"""Learner-run, read-only access to this lab's Redis response objects.

Reads the existing managed config named by SR_REDIS_CONFIG_FILE only when
invoked. It never creates a credential file or places a password in argv.
Docker CLI's opts.ValidateEnv resolves --env NAME from its process environment:
https://github.com/docker/cli/blob/master/opts/env.go
https://github.com/docker/cli/blob/master/cli/command/container/exec.go
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import subprocess
import sys


CONTAINER = "sr-learning-vllm-sr-redis"
COMMANDS = frozenset({"PING", "TYPE", "TTL", "GET"})
KEY = re.compile(r"sr:response:resp_[A-Za-z0-9_-]+")
TOKEN = re.compile(r"[A-Za-z0-9_-]+")


class ReaderError(Exception):
    """An expected failure whose message contains no credential material."""


def managed_password(text: str) -> str:
    """Accept only the managed, single unquoted requirepass directive."""
    password = None
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        fields = stripped.split()
        if (len(fields) != 2 or fields[0] != "requirepass"
                or TOKEN.fullmatch(fields[1]) is None or password is not None):
            raise ReaderError("Unsupported managed Redis config format.")
        password = fields[1]
    if password is None:
        raise ReaderError("Managed Redis password directive is missing.")
    return password


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", help="PING, TYPE, TTL or GET")
    parser.add_argument("key", nargs="?", help="Exact sr:response:resp_... key")
    args = parser.parse_args(argv)
    command = args.command.upper()
    try:
        if command not in COMMANDS:
            raise ReaderError("Unsupported command. Use PING, TYPE, TTL or GET.")
        if command == "PING":
            if args.key is not None:
                raise ReaderError("PING does not accept a key.")
        elif args.key is None or KEY.fullmatch(args.key) is None:
            raise ReaderError("Provide an exact lab response key: sr:response:resp_...")
        source = os.environ.get("SR_REDIS_CONFIG_FILE", "")
        if not source.strip():
            raise ReaderError("Set SR_REDIS_CONFIG_FILE to the existing managed config.")
        try:
            text = Path(source).read_text(encoding="utf-8")
        except (OSError, UnicodeError, ValueError):
            raise ReaderError("The selected Redis config could not be read.") from None
        password = managed_password(text)
    except ReaderError as error:
        print(str(error), file=sys.stderr)
        return 2

    environment = os.environ.copy()
    environment["REDISCLI_AUTH"] = password
    command_args = [
        "docker", "exec", "--env", "REDISCLI_AUTH", CONTAINER,
        "redis-cli", "-e", "--raw", "-n", "0", command,
    ]
    if args.key is not None:
        command_args.append(args.key)
    try:
        result = subprocess.run(
            command_args, env=environment, capture_output=True,
            text=True, timeout=30, check=False,
        )
    except subprocess.TimeoutExpired:
        print("Redis read timed out.", file=sys.stderr)
        return 124
    except OSError:
        print("The Docker reader process could not be started.", file=sys.stderr)
        return 127

    stdout, stderr = result.stdout or "", result.stderr or ""
    sys.stdout.write(stdout.replace(password, "[redacted]"))
    sys.stderr.write(stderr.replace(password, "[redacted]"))
    if result.returncode != 0:
        print("Redis read failed; authentication and the requested operation are not verified.", file=sys.stderr)
        return result.returncode
    if command == "PING" and stdout.strip() != "PONG":
        print("Redis PING did not return the expected PONG.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
