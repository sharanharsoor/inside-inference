docker version --format 'Client={{.Client.Version}} {{.Client.Os}}/{{.Client.Arch}} Server={{.Server.Version}} {{.Server.Os}}/{{.Server.Arch}}' \
  | tee "$PHASE0_EVIDENCE/docker-version.txt"
docker context show | tee "$PHASE0_EVIDENCE/docker-context.txt"
