#!/bin/sh
# Supply a scratch directory. Go caches and binary remain within it.
set -eu
asset=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$1"
cd "$1"
export GOPATH="$PWD/go" GOMODCACHE="$PWD/go/pkg/mod" GOCACHE="$PWD/go-cache"
export GOENV=off GOWORK=off GOTOOLCHAIN=local CGO_ENABLED=0
export GOSUMDB=sum.golang.org GOPRIVATE= GONOSUMDB= GONOPROXY=
export GOPROXY="${GOPROXY:-https://proxy.golang.org}"
mkdir -p "$GOPATH" "$GOCACHE" bin
go mod download -json github.com/llm-d/llm-d-inference-sim@v0.8.2 > sim-source.json || { cat sim-source.json; exit 1; }
base="$PWD"
moddir=$(python3 - <<'PY'
import json
m = json.load(open("sim-source.json"))
assert m["Sum"] == "h1:Flumspegw+CKkJH/UBJs0cYtZj3frgyoKHd6NOsQpLg="
print(m["Dir"])
PY
)
cd "$moddir"
go build -p 3 -mod=readonly -o "$base/bin/sim-bridge" "$asset/sim_bridge.go"
go version -m "$base/bin/sim-bridge" >"$base/bridge-version.txt"
