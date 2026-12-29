export NODE_IMAGE='kindest/node@sha256:a1ed56cfb0e7b93589bdf97c8cd566405a265939e3620fc4f5de89adff580ae5'
docker --host unix:///var/run/docker.sock image inspect "$NODE_IMAGE" >/dev/null 2>&1 ||
  docker --host unix:///var/run/docker.sock pull --platform linux/arm64 "$NODE_IMAGE"
docker --host unix:///var/run/docker.sock image inspect python:3.11-slim >/dev/null 2>&1 ||
  docker --host unix:///var/run/docker.sock pull --platform linux/arm64 python:3.11-slim
python3 -u "$P8/kind_lab.py" "$PHASE8/bin" "$E8/kind.json"
