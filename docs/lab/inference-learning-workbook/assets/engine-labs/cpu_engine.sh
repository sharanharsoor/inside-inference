#!/bin/sh
# Start an isolated CPU server on a loopback port. The model folder is read-only.
set -eu
case "${1:-}" in
  off) flag=--disable-prefix-caching; bytes=268435456; seqs=4 ;;
  on) flag=--enable-prefix-caching; bytes=268435456; seqs=4 ;;
  pressure) flag=--enable-prefix-caching; bytes=33554432; seqs=2 ;;
  roomy) flag=--enable-prefix-caching; bytes=50331648; seqs=2 ;;
  *) echo 'Use off, on, pressure or roomy'; exit 2 ;;
esac
: "${CPU_MODEL:?Set CPU_MODEL to the full path of the HF Qwen checkpoint}"
test -s "$CPU_MODEL/model.safetensors"
exec docker run --rm --name "guide-cpu-$1" -p "127.0.0.1:${PHASE54_PORT:-18010}:8000" \
  --shm-size 1g --memory 7g -e HF_HUB_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1 \
  -e OMP_NUM_THREADS=6 -e VLLM_CPU_OMP_THREADS_BIND=0-5 \
  -v "$CPU_MODEL:/models/qwen05-hf:ro" \
  vllm/vllm-openai-cpu:v0.35.0 /models/qwen05-hf \
  --host 0.0.0.0 --port 8000 --served-model-name lab-engine \
  --max-model-len 2048 --max-num-seqs "$seqs" --max-num-batched-tokens "${CPU_BATCH_BUDGET:-512}" \
  --kv-cache-memory-bytes "$bytes" --block-size 32 --dtype bfloat16 \
  --enable-chunked-prefill --enable-prompt-tokens-details \
  --enable-logging-iteration-details --enable-per-request-metrics --enforce-eager "$flag"
