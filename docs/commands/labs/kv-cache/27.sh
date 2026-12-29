export LMCACHE_IMAGE="$(cat "$ENGINE_LAB/evidence/kv/lmcache-image-digest.txt")"
docker run --rm --name inference-lab-kv-engine --gpus all --network host --ipc host \
  -v "$ENGINE_LAB/models/qwen05-hf:/models/lab-model:ro" \
  --entrypoint vllm "$LMCACHE_IMAGE" serve /models/lab-model \
  --host 127.0.0.1 --port 8010 --served-model-name lab-engine \
  --max-model-len 2048 --max-num-seqs 2 --kv-cache-memory-bytes 268435456 \
  --kv-transfer-config '{"kv_connector":"LMCacheMPConnector","kv_connector_module_path":"lmcache.integration.vllm.lmcache_mp_connector","kv_role":"kv_both","kv_connector_extra_config":{"lmcache.mp.host":"127.0.0.1","lmcache.mp.port":5555}}'
