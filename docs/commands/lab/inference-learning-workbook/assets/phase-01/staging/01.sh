docker ps -a --filter name=staging-lab- --format '{{.Names}}'
for port in 8470 8471 9289 9580 50441 6769; do
  lsof -nP -iTCP:"$port" -sTCP:LISTEN || true
done
