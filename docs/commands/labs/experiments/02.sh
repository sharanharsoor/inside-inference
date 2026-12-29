export RUN="$(mktemp -d "$ROOT_LAB/replay.XXXXXXXX")"
export XDG_STATE_HOME="$RUN/state" XDG_CACHE_HOME="$RUN/cache"
mkdir -p "$RUN/router" "$XDG_STATE_HOME" "$XDG_CACHE_HOME"
cd "$RUN/router" || exit 1
cp "$BOOK/assets/phase-01"/retention-808?.yaml .
lab_router_start() {
  "$SR_CLI" config validate --config "$PWD/$1" &&
  "$SR_CLI" serve --config "$PWD/$1" --replace-active-config \
    --target docker --runtime docker --minimal \
    --router-image ghcr.io/vllm-project/semantic-router/vllm-sr:v0.4.0 \
    --envoy-image envoyproxy/envoy:v1.35.3 --image-pull-policy never
}
