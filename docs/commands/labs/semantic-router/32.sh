docker inspect --format '{{.Name}}: {{json .HostConfig.PortBindings}}' \
  sr-learning-vllm-sr-router-container
curl --silent --show-error --include --max-time 10 http://127.0.0.1:9080/health
sr_cli status router
