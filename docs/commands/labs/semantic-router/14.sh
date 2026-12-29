docker inspect --format '{{.Name}}: {{json .HostConfig.PortBindings}}' \
  sr-learning-vllm-sr-router-container sr-learning-vllm-sr-envoy-container \
  > "$SR_EVIDENCE/port-bindings.txt"
docker inspect --format '{{.Name}}{{range .Mounts}}{{printf "\n  %s -> %s [%s]" .Source .Destination .Type}}{{end}}' \
  sr-learning-vllm-sr-router-container sr-learning-vllm-sr-envoy-container \
  > "$SR_EVIDENCE/mounts.txt"
docker inspect --format '{{.Name}}: {{range $name, $net := .NetworkSettings.Networks}}{{$name}} {{end}}' \
  sr-learning-vllm-sr-router-container sr-learning-vllm-sr-envoy-container sr-learning-vllm-sr-redis \
  > "$SR_EVIDENCE/networks.txt"
docker image inspect --format '{{json .RepoTags}} {{json .RepoDigests}} {{.Id}} {{.Os}}/{{.Architecture}}' \
  ghcr.io/vllm-project/semantic-router/vllm-sr:v0.4.0 envoyproxy/envoy:v1.35.3 \
  > "$SR_EVIDENCE/images.txt"
