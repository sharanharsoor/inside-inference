export CODEC_LAB="$(mktemp -d "$HOME/codec-replay.XXXXXXXX")"
export GOWORK=off
git clone --filter=blob:none --no-checkout \
  https://github.com/vllm-project/semantic-router.git "$CODEC_LAB/repository"
git -C "$CODEC_LAB/repository" worktree add --detach "$CODEC_LAB/release" \
  6573123715e214a9eaa3ad23372ee5157411e519
git -C "$CODEC_LAB/repository" worktree add --detach "$CODEC_LAB/target-main" \
  5b37ea275876c0e27333bca54d1b773b740d9937
for version in release target-main; do
  (
    cd "$CODEC_LAB/$version/src/semantic-router" || exit 1
    go run -mod=readonly "$BOOK/assets/phase-09/codec_probe.go" "$(git rev-parse HEAD)"
  ) > "$CODEC_LAB/codec-$version.json" || break
done
(
  cd "$CODEC_LAB/target-main/src/semantic-router" || exit 1
  go test -mod=readonly ./pkg/protocolcodec -count=1 \
    -run '^TestVLLM(RepliesDecode|StreamsTranslateToEveryClient)$' -v
)
