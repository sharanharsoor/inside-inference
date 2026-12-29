#!/bin/bash
# Start only cached images. The model weights and adapter are mounted read-only.
set -euo pipefail
base="$(cd "$(dirname "$0")" && pwd)"
tools="$base/../phase-08"
: "${CPU_MODEL:?Full path to a Qwen2.5-0.5B-Instruct HF checkpoint required}"
: "${POOL_STATE:?Choose a new directory for private pool state}"
test -s "$CPU_MODEL/model.safetensors"
mkdir -m700 "$POOL_STATE"
cd "$POOL_STATE"
for name in host a b epp proxy; do
    if docker inspect "pool9-$name" >/dev/null 2>&1; then echo "Existing pool9-$name"; exit 1; fi
done
sed -e 's/address: 127.0.0.1, port_value: 18899/address: 0.0.0.0, port_value: 18899/' \
    -e 's|path: /v1/completions|path: /v1/chat/completions|' -e 's/timeout: 10s/timeout: 60s/g' "$tools/proxy.yaml" >pool.yaml
docker run --pull never -d --name pool9-host --memory 384m -p 127.0.0.1:18010:18899 python:3.11-slim sleep 1800 >host.id
for r in a b; do
    if [ "$r" = a ]; then addr=127.0.0.2; port=18001; cpu=0-3; else addr=127.0.0.3; port=18002; cpu=4-7; fi
    docker run --pull never -d --name "pool9-$r" --network container:pool9-host --shm-size 1g --memory 5g \
      -e HF_HUB_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1 -e OMP_NUM_THREADS=4 \
      -e VLLM_CPU_OMP_THREADS_BIND="$cpu" -e VLLM_HOST_IP="$addr" -e PYTHONPATH=/guide \
      -v "$base/compat.py:/guide/compat.py:ro" -v "$CPU_MODEL:/models/qwen05-hf:ro" \
      vllm/vllm-openai-cpu:v0.35.0 /models/qwen05-hf --host "$addr" --port "$port" \
      --served-model-name lab-engine --max-model-len 2048 --max-num-seqs 1 --max-num-batched-tokens 512 \
      --kv-cache-memory-bytes 134217728 --block-size 32 --dtype bfloat16 --enable-chunked-prefill \
      --enable-prefix-caching --enforce-eager --middleware compat.lab_response >"$r.id"
done
docker create --pull never --name pool9-epp --network container:pool9-host --memory 512m \
    ghcr.io/llm-d/llm-d-router-endpoint-picker:v1.0.0 --config-file=/epp.yaml --pool-name=pair \
    --pool-namespace=lab --secure-serving=false --emit-endpoint-scores --refresh-metrics-interval=100ms --v=4 >epp.id
docker cp "$tools/epp.yaml" pool9-epp:/epp.yaml
docker cp "$tools/endpoints.json" pool9-epp:/endpoints.json
docker create --pull never --name pool9-proxy --network container:pool9-host --memory 256m \
    --entrypoint /usr/local/bin/envoy --user 10001:10001 envoyproxy/envoy:v1.35.3 \
    -c /pool.yaml --concurrency 1 --log-level warning >proxy.id
chmod 644 pool.yaml
docker cp pool.yaml pool9-proxy:/pool.yaml
docker exec -i pool9-host python - <<'PY'
import time,urllib.request
for url in ("http://127.0.0.2:18001/health","http://127.0.0.3:18002/health"):
    for _ in range(120):
        try:
            with urllib.request.urlopen(url,timeout=3) as r:
                assert r.status==200
                print(url,r.status)
                break
        except OSError:
            time.sleep(1)
    else: raise SystemExit("A replica failed to start")
PY
docker start pool9-epp pool9-proxy
