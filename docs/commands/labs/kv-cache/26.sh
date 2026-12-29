export LMCACHE_IMAGE="$(cat "$ENGINE_LAB/evidence/kv/lmcache-image-digest.txt")"
docker run --rm --name inference-lab-kv-store --gpus all --network host --ipc host \
  --entrypoint lmcache "$LMCACHE_IMAGE" server \
  --host 127.0.0.1 --port 5555 --l1-size-gb 1 --eviction-policy LRU --chunk-size 16
