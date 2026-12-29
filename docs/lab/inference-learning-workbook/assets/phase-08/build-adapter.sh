#!/bin/sh
set -eu
asset=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$1/bin"
cd "$1"
export GOPATH="$PWD/go" GOMODCACHE="$PWD/go/pkg/mod" GOCACHE="$PWD/go-cache"
export GOENV=off GOWORK=off GOTOOLCHAIN=local CGO_ENABLED=0 GOPROXY=off
GOOS=linux GOARCH=arm64 go build -trimpath -p 2 -o "$PWD/bin/queue-adapter-linux" "$asset/queue_adapter.go"
