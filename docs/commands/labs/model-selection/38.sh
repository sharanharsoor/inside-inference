git clone --filter=blob:none --single-branch --branch v0.4.0 \
  https://github.com/vllm-project/semantic-router.git "$PHASE2/source"
git -C "$PHASE2/source" rev-parse HEAD > "$PHASE2/evidence/source-sha.txt"
grep -rnE 'def serve|def container_start|def start_vllm_sr' "$PHASE2/source/src/vllm-sr"
grep -rnE 'func .*Process|routing_decision|select.*Decision' "$PHASE2/source/src/semantic-router/pkg"
grep -rnE 'response_cache|cache_hit|StoreResponse|persistResponseObject' "$PHASE2/source/src/semantic-router/pkg"
find "$PHASE2/source/src" -type f -name '*test*' | grep -E 'keyword|decision|cache|status|config_apply'
