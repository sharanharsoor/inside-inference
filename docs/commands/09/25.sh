for version in release later; do
  (
    cd "$RUN/$version/src/semantic-router" || exit 1
    go run -mod=readonly "$P9/codec_probe.go" "$(git rev-parse HEAD)"
  ) > "$RUN/$version.json" || break
done

(
  cd "$RUN/later/src/semantic-router" || exit 1
  go run -mod=readonly "$BASE/examples/capstone/fields.go" \
    "$(git rev-parse HEAD)" > "$RUN/fields.json" &&
  go test -mod=readonly ./pkg/protocolcodec -count=1 \
    -run '^TestVLLM(RepliesDecode|StreamsTranslateToEveryClient|ServingMetadataDiagnostics|OmniNonTextChunkIsRefused)$' -v
)
