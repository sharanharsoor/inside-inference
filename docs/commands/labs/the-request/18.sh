docker image inspect \
  --format 'Tags={{json .RepoTags}} ID={{.Id}} Digests={{json .RepoDigests}} Platform={{.Os}}/{{.Architecture}} Exposed={{json .Config.ExposedPorts}} Revision={{with index .Config "Labels"}}{{with index . "org.opencontainers.image.revision"}}{{.}}{{else}}not-recorded{{end}}{{else}}not-recorded{{end}}' \
  ghcr.io/vllm-project/semantic-router/vllm-sr:v0.4.0 \
  envoyproxy/envoy:v1.35.3 \
  | tee "$PHASE0_EVIDENCE/image-provenance.txt"
