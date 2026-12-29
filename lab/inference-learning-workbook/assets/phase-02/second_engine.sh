#!/bin/sh
# Start an isolated CPU server on a loopback port. The model folder is read-only.
set -eu
here="$(cd "$(dirname "$0")" && pwd)"
: "${CPU_MODEL:?Set CPU_MODEL to the full path of the Phase 3 SmolLM2 checkpoint}"
test -s "$CPU_MODEL/model.safetensors"
exec docker run --rm --name "guide-second-engine" -p "127.0.0.1:${PHASE54_PORT:-18011}:8000" \
  --shm-size 1g --memory 5g -e HF_HUB_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1 \
  -e OMP_NUM_THREADS=4 -e VLLM_CPU_OMP_THREADS_BIND=6-9 \
  -v "$CPU_MODEL:/models/smol135-hf:ro" \
  -v "$here/../phase-09/compat.py:/guide/compat.py:ro" -e PYTHONPATH=/guide \
  vllm/vllm-openai-cpu:v0.35.0 /models/smol135-hf \
  --host 0.0.0.0 --port 8000 --served-model-name lab-smol \
  --max-model-len 2048 --max-num-seqs "4" --max-num-batched-tokens 512 \
  --kv-cache-memory-bytes "268435456" --block-size 32 --dtype bfloat16 \
  --enable-chunked-prefill  \
  --enable-prefix-caching --enforce-eager --middleware compat.lab_response
