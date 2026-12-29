docker pull lmcache/vllm-openai:latest
export LMCACHE_IMAGE="$(docker image inspect --format '{{index .RepoDigests 0}}' lmcache/vllm-openai:latest)"
printf '%s\n' "$LMCACHE_IMAGE" > "$ENGINE_LAB/evidence/kv/lmcache-image-digest.txt"
docker run --rm --entrypoint python "$LMCACHE_IMAGE" -c 'import importlib.metadata as m; print({n:m.version(n) for n in ["vllm","lmcache","torch"]})'
docker run --rm --entrypoint lmcache "$LMCACHE_IMAGE" server --help > "$ENGINE_LAB/evidence/kv/lmcache-server-help.txt"
