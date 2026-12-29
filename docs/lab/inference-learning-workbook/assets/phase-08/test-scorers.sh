#!/bin/sh
# Validate and run two upstream Endpoint Picker plugin packages in isolation.
set -eu
asset=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$1"
cd "$1"
export GOPATH="$PWD/go" GOMODCACHE="$PWD/go/pkg/mod" GOCACHE="$PWD/go-cache"
export GOENV=off GOWORK=off GOTOOLCHAIN=local CGO_ENABLED=0
export GOSUMDB=sum.golang.org GOPRIVATE= GONOSUMDB= GONOPROXY=
export GOPROXY="${GOPROXY:-https://proxy.golang.org}"
export KUBECONFIG=/dev/null
base="$PWD"
mkdir -p bin
go mod download -json github.com/llm-d/llm-d-router@v1.0.0 > score-source.json || { cat score-source.json; exit 1; }
module=$(python3 - <<'PY'
import json
m=json.load(open("score-source.json"))
assert m["Sum"] == "h1:Ucll7Nb9VRLRGplSy006AxMs2AxORZjULI5le/parEQ="
print(m["Dir"])
PY
)
cd "$module"
plugins=./pkg/epp/framework/plugins/scheduling/scorer
go test -p 3 -mod=readonly -count=1 -run '^Test(QueueScorer|PrefixPluginScore)' -v \
    "$plugins/queuedepth" "$plugins/prefix" >"$base/scorer-tests.txt"
go build -p 3 -mod=readonly -o "$base/bin/score" "$asset/score.go"
