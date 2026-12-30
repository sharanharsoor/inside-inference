"""Check Chapter 9's archived Go results against a local Semantic Router checkout."""

import argparse
import difflib
import os
import subprocess
import tempfile
from pathlib import Path

REV = "8494d7fda50eeff07d4a28631399b945b6628f88"
ASSETS = Path(__file__).resolve().parents[1] / "examples/capstone/usage"
HELPERS = ("client_streaming_usage.go", "usage.go")


def copy_sources(checkout, root, env):
    """Build a small, temporary Go module from pinned Git objects, leaving HEAD alone."""
    git = ["git", "--no-replace-objects", "-C", str(checkout)]
    module = "src/semantic-router/"
    selection = [
        "go.mod",
        "go.sum",
        "pkg/llmprotocol",
        "pkg/protocolcodec",
        *("pkg/looper/" + name for name in HELPERS),
    ]
    paths = subprocess.check_output(
        [*git, "ls-tree", "-r", "--name-only", REV, "--",
         *(module + item for item in selection)],
        text=True,
        env=env,
    ).splitlines()
    for path in paths:
        if not path.endswith((".go", "go.mod", "go.sum")) or path.endswith("_test.go"):
            continue
        rel = Path(path).relative_to(module)
        if ".." in rel.parts or rel.is_absolute():
            raise ValueError("Unexpected source path")
        data = subprocess.check_output([*git, "cat-file", "blob", REV + ":" + path], env=env)
        if rel.parent == Path("pkg/looper"):
            # Call the two unexported helpers without pulling in the entire service.
            if rel.name not in HELPERS or data.count(b"package looper\n") != 1:
                raise ValueError("Unexpected Looper package or filename")
            data = data.replace(b"package looper\n", b"package main\n")
            rel = Path(rel.name)
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)


def run(checkout):
    with tempfile.TemporaryDirectory(prefix="inference-replay-") as scratch:
        root = Path(scratch)
        env = dict(
            os.environ,
            GIT_NO_LAZY_FETCH="1", GOWORK="off", GOENV="off", GOFLAGS="",
            GOPROXY="off", GONOPROXY="none", GOTOOLCHAIN="local", GOCACHEPROG="",
            GOCACHE=str(root / "cache"), GOMODCACHE=str(root / "modules"),
        )
        copy_sources(checkout, root, env)
        for name, extra in (("totals", ()), ("stream", HELPERS)):
            src = name + ".go"
            (root / src).write_bytes((ASSETS / src).read_bytes())
            actual = subprocess.check_output(
                ["go", "run", "-mod=readonly", src, *extra],
                text=True, cwd=root, env=env,
            )
            expected = (ASSETS / (name + ".txt")).read_text(encoding="utf-8")
            if actual != expected:
                print("".join(difflib.unified_diff(
                    expected.splitlines(True), actual.splitlines(True),
                    fromfile="recorded", tofile="replayed",
                )))
                raise SystemExit(f"{name} differs from the recorded run")
            print(f"{REV[:7]}  {name}  matched")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path, help="Semantic Router clone with the pinned objects")
    run(parser.parse_args().checkout.resolve())
