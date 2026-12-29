#!/bin/sh
# Apple Silicon lab only. Fetch pinned client binaries and build a static Linux simulator.
# Run build-bridge.sh first to create the isolated module cache and verify the module.
set -eu
test "$(uname -s)/$(uname -m)" = Darwin/arm64
cd "$1"
test -f sim-source.json
export KUBECONFIG=/dev/null
fetch() {
    binary="bin/$1"
    url="$2"
    expected="$3"
    if [ ! -f "$binary" ]; then
        curl --proto '=https' --proto-redir '=https' -fLsS --retry 2 --max-time 180 "$url" -o "$binary.part"
        test "$(shasum -a 256 "$binary.part" | awk '{print $1}')" = "$expected"
        mv "$binary.part" "$binary"
    fi
    test "$(shasum -a 256 "$binary" | awk '{print $1}')" = "$expected"
    chmod u+x "$binary"
}
fetch kind https://github.com/kubernetes-sigs/kind/releases/download/v0.33.0/kind-darwin-arm64 \
    0c8c7dbe5e23594a198b786c4bc13dacc101fa6196b0cb0b23a1ca44e61f4b4f
fetch kubectl https://dl.k8s.io/release/v1.37.0/bin/darwin/arm64/kubectl \
    583beedaebe422e71d3f1a96acef8b1fef86ea2f09a45ad01aa6c9ce287c1380
bin/kind version
bin/kubectl version --client
export GOPATH="$PWD/go" GOMODCACHE="$PWD/go/pkg/mod" GOCACHE="$PWD/go-cache"
export GOENV=off GOWORK=off GOTOOLCHAIN=local CGO_ENABLED=0
export GOSUMDB=sum.golang.org GOPRIVATE= GONOSUMDB= GONOPROXY=
export GOPROXY="${GOPROXY:-https://proxy.golang.org}"
base="$PWD"
cd "$GOMODCACHE/github.com/llm-d/llm-d-inference-sim@v0.8.2"
GOOS=linux GOARCH=arm64 go build -p 3 -mod=readonly -o "$base/bin/simulator-linux" ./cmd/llm-d-inference-sim/main.go
go version -m "$base/bin/simulator-linux" > "$base/linux-version.txt"
