#!/bin/bash
# Run the optional Chapter 1 experiment, one checkpoint at a time.
set +x
set -euo pipefail
umask 077
unset CDPATH PYTHONPATH PYTHONHOME PYTHONOPTIMIZE
export PYTHONDONTWRITEBYTECODE=1

fail() { printf '%s\n' "$1" >&2; exit 1; }

case ${1:-help} in
    help|-h|--help)
        cat <<'HELP'
From the repository root, use one shell for all steps.
  export SR_CLI=/absolute/path/to/.venv/bin/vllm-sr
  export ORDER_LAB="$(mktemp -d "$HOME/orders.XXXXXXXX")"
  bash tools/replay_orders.sh check
  bash tools/replay_orders.sh base
  bash tools/replay_orders.sh plan
  bash tools/replay_orders.sh move
  bash tools/replay_orders.sh restore
  bash tools/replay_orders.sh stop

Use vllm-sr 0.4.0, Python 3 and local Docker with host.docker.internal.
The first start may download images. No hosted model is used.
Keep ORDER_LAB private. Docker volumes and the lab files may remain
after stop. You can stop early with the same command.
HELP
        exit 0 ;;
    check|base|plan|move|restore|stop) stage=$1 ;;
    *) fail 'Use check, base, plan, move, restore, stop or --help.' ;;
esac
[[ $# == 1 ]] || fail 'Choose one stage per command.'
assets="$PWD/lab/inference-learning-workbook/assets/phase-01"
[[ -f "$assets/retention_control.py" ]] || fail 'Run from the repository root.'
[[ ${SR_CLI:-} == /* && -f $SR_CLI && -x $SR_CLI ]] ||
    fail 'Export SR_CLI as the absolute path to vllm-sr 0.4.0.'
[[ ${ORDER_LAB:-} == /* && -d $ORDER_LAB && ! -L $ORDER_LAB ]] ||
    fail 'Export a fresh private ORDER_LAB directory. See --help.'
export ORDER_LAB SR_CLI
python3 -B - "$stage" <<'PY'
import os, sys
from pathlib import Path

root = Path(os.environ["ORDER_LAB"]).resolve()
if Path.home().resolve() not in root.parents:
    sys.exit("Use a private directory under your home folder.")
if root.stat().st_uid != os.getuid() or root.stat().st_mode & 0o077:
    sys.exit("ORDER_LAB must be owned by you and private. See --help.")
if sys.argv[1] in ("base", "check") and any(root.iterdir()):
    sys.exit("ORDER_LAB must be empty for check or base. See --help.")
PY

# Use the same isolated state and ports in every invocation.
for name in "${!VLLM_SR_@}"; do unset "$name"; done
export VLLM_SR_STACK_NAME=deep-lab VLLM_SR_PORT_OFFSET=300
export XDG_STATE_HOME="$ORDER_LAB/state" XDG_CACHE_HOME="$ORDER_LAB/cache"
export VLLM_SR_STATE_ROOT_DIR="$ORDER_LAB/router"
export SR_REDIS_CONFIG_FILE="$ORDER_LAB/router/.vllm-sr/storage-secrets/redis.deep-lab.conf"
export NO_PROXY=localhost,127.0.0.1 no_proxy=localhost,127.0.0.1
cd "$ORDER_LAB"
version=$("$SR_CLI" --version 2>/dev/null) || fail 'Cannot run SR_CLI.'
[[ $version == 'vllm-sr version: 0.4.0' ]] || fail 'Use vllm-sr version 0.4.0.'
endpoint=${DOCKER_HOST:-}
if [[ -z $endpoint || -n ${DOCKER_CONTEXT:-} ]]; then
    endpoint=$(docker context inspect --format '{{.Endpoints.docker.Host}}' 2>/dev/null) ||
        fail 'Cannot inspect the local Docker context.'
fi
[[ $endpoint == unix://* ]] || fail 'This lab needs a local Docker socket.'
engine=$(docker info --format '{{.ID}}' 2>/dev/null) || fail 'Local Docker is unavailable.'
[[ -n $engine ]] || fail 'Cannot identify the Docker engine.'

lab_containers() {
    docker ps -a --no-trunc --filter name=deep-lab --format '{{.Names}} {{.ID}}' |
        LC_ALL=C sort
}

free_ports() {
    python3 -B - "$@" <<'PY'
import socket, sys
for port in sys.argv[1:]:
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("127.0.0.1", int(port)))
        except OSError:
            sys.exit(f"Local port {port} is unavailable. Leave its owner running.")
PY
}

current=$(lab_containers)
if [[ $stage == check || $stage == base ]]; then
    [[ -z $current ]] || fail 'A deep-lab container already exists, possibly stopped.'
    networks=$(docker network ls --filter name=deep-lab --format '{{.Name}}')
    volumes=$(docker volume ls --filter name=deep-lab --format '{{.Name}}')
    [[ -z $networks && -z $volumes ]] ||
        fail 'Found a deep-lab network or volume. Inspect it separately before reuse.'
    free_ports 8380 8381 9199 9490 50351 6679 18001 18002
    echo 'Local Docker, CLI version, stack names and ports passed preflight.'
    [[ $stage != check ]] || exit 0
    mkdir router "$XDG_STATE_HOME" "$XDG_CACHE_HOME"
    cp "$assets"/retention-808[01].yaml router/
    printf '%s\n' "$engine" > engine
else
    [[ -f engine && -f containers && -d router && ! -L router ]] ||
        fail 'This directory has no recorded start. See --help.'
    [[ $engine == "$(cat engine)" && -n $current && $current == "$(cat containers)" ]] ||
        fail 'Docker engine or container identities changed. No action taken.'
fi
mkdir .step-lock 2>/dev/null || fail 'Another step may still be active.'
trap 'rmdir "$ORDER_LAB/.step-lock"' EXIT
cd router

if [[ $stage == stop ]]; then
    "$SR_CLI" stop >/dev/null 2>&1 || fail 'Stop failed. Inspect the deep-lab containers.'
    remaining=$(lab_containers)
    [[ -z $remaining ]] || fail 'Some deep-lab containers remain. Inspect docker ps -a.'
    echo 'No deep-lab containers remain. Keep the lab directory private.'
    echo 'Docker volumes may remain. No volumes were pruned.'
    exit 0
fi

previous=none
if [[ -f ../completed ]]; then previous=$(cat ../completed); fi
case "$previous/$stage" in
    none/base)       config=8080; snapshot=base;     control=retention ;;
    base/plan)       config=8081; snapshot=planned;  control= ;;
    plan/move)       config=8081; snapshot=changed;  control=retention-changed ;;
    move/restore)    config=8080; snapshot=restored; control=retention-restored ;;
    *) fail 'Run base, plan, move, restore in order. You can also stop.' ;;
esac
[[ ! -e $snapshot.json && ! -e $control.json ]] ||
    fail 'Evidence for this stage already exists. Keep it and stop.'
file="retention-$config.yaml"
cmp -s "$assets/$file" "$file" || fail 'The lab configuration changed. Stop and inspect.'
if [[ $stage != base ]]; then free_ports "$((config + 300))" 18002; fi

if [[ $stage == plan ]]; then
    "$SR_CLI" config plan --config "$file" --endpoint http://127.0.0.1:8380 \
        --mode merge 2>/dev/null | python3 -B -c '
import json, sys
plan = json.load(sys.stdin)
report = {k: plan[k] for k in ("valid", "changed", "mode")}
with open("merge-plan.json", "x") as out:
    json.dump(report, out, indent=2)
if not report["valid"] or not report["changed"]:
    sys.exit("The plan did not report a valid change.")
print("The router accepted a proposed change. Now check the live ports.")
' || fail 'Could not confirm the proposed configuration.'
else
    policy=never
    if [[ $stage == base ]]; then policy=ifnotpresent; fi
    echo "Starting deep-lab with router management on container port $config."
    "$SR_CLI" config validate --config "$PWD/$file" >/dev/null 2>&1 ||
        fail 'The CLI rejected the workbook configuration.'
    result=0
    "$SR_CLI" serve --config "$PWD/$file" --replace-active-config \
        --target docker --runtime docker --minimal \
        --router-image ghcr.io/vllm-project/semantic-router/vllm-sr:v0.4.0 \
        --envoy-image envoyproxy/envoy:v1.35.3 --image-pull-policy "$policy" \
        >/dev/null 2>&1 || result=$?
    # Save ownership even after a partial start so stop can handle it.
    lab_containers > ../containers
    [[ $result == 0 ]] || fail 'Startup failed. Inspect deep-lab and run stop if needed.'
fi

python3 -B "$assets/stack_probe.py" "$snapshot.json" >/dev/null 2>&1 ||
    fail 'Could not capture the stack. Inspect deep-lab before continuing.'
if [[ -n $control ]]; then
    python3 -B "$assets/retention_control.py" "$control.json" >/dev/null 2>&1 ||
        fail 'The seven requests did not complete. Keep the private evidence and stop.'
fi

python3 -B - "$snapshot" "$control" <<'PY'
import json, sys
from http.client import HTTPConnection
from pathlib import Path

def read(name):
    return json.loads(Path(name + ".json").read_text())

snapshot, control = sys.argv[1:]
data = read(snapshot)
print(next(line for line in data["status"] if line.startswith("Router ")))
active = "8381" if snapshot == "changed" else "8380"
for port, response in data["health"].items():
    print("GET /health", port, response.get("status", response.get("error")))
if data["health"][active].get("status") != 200:
    sys.exit("The expected management listener did not return HTTP 200.")
if control:
    rows = read(control)["rows"]
    print("Operation             HTTP   Backend calls    Reply")
    for row in rows:
        answer = row["answer"]
        if answer not in ("Noted.", "UNKNOWN", "ORD-42", None):
            sys.exit("Unexpected handler reply. Inspect the private evidence.")
        print(f'{row["label"]:<22}{row["code"]} {row["backend_calls"]:>10}         {answer or "-"}')
    if [r["code"] for r in rows] != [200, 200, 200, 200, 404, 200, 200]:
        sys.exit("The HTTP results differ from the seven-call control.")
    if [r["backend_calls"] for r in rows] != [1, 0, 1, 1, 0, 1, 0]:
        sys.exit("The backend visit counts differ from the control.")
    print("Redis TTL for first turn and linked turn", rows[0]["ttl"], rows[3]["ttl"])

if snapshot == "restored":
    first = read("retention")["rows"][0]
    conn = HTTPConnection("127.0.0.1", 9199, timeout=15)
    try:
        conn.request("GET", "/v1/responses/" + first["id"])
        response = conn.getresponse()
        obj = json.loads(response.read())
    finally:
        conn.close()
    result = dict(status=response.status, original=first["id"],
                  id=obj.get("id"), answer=obj.get("output_text"))
    with open("post-restart.json", "x") as out:
        json.dump(result, out, indent=2)
    if response.status != 200 or result["id"] != first["id"] or result["answer"] != first["answer"]:
        sys.exit("The first response could not be verified after both restarts.")
    print("The original ID and answer still match after both restarts.")
PY
printf '%s\n' "$stage" > ../completed
echo "Saved $snapshot.json in the private router directory."
