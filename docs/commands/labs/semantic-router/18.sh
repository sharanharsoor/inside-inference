docker exec -i sr-learning-vllm-sr-router-container python3 - <<'PY'
import json, os, yaml
with open(os.environ['VLLM_SR_RUNTIME_CONFIG_PATH']) as stream:
    c = yaml.safe_load(stream) or {}
g = c.get('global') or {}
s = (g.get('services') or {}).get('response_api') or {}
r = s.get('redis') or {}
k = (g.get('stores') or {}).get('response_cache') or {}
print(json.dumps({'response_api': {'enabled': s.get('enabled'), 'store_backend': s.get('store_backend'), 'redis_address': r.get('address')}, 'response_cache_explicit_fields': {name: k[name] for name in ('enabled', 'backend_type') if name in k}}, indent=2))
PY
docker logs --tail 5000 sr-learning-vllm-sr-router-container 2>&1 \
  | grep -E '"(redis_store_initialized|response_api_initialized|response_api_store_init_failed)"'
