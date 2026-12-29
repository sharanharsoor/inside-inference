grep -rnE 'class Scheduler|class .*ModelRunner|class EngineCore' "$ENGINE_LAB/src/vllm/vllm/v1" > "$ENGINE_LAB/evidence/vllm-code-map.txt"
grep -rnE 'def create_chat_completion|class OpenAIServing' "$ENGINE_LAB/src/vllm/vllm/entrypoints" >> "$ENGINE_LAB/evidence/vllm-code-map.txt"
grep -rnE 'block_table|KVCacheManager|allocate_slots' "$ENGINE_LAB/src/vllm/vllm/v1" > "$ENGINE_LAB/evidence/vllm-kv-map.txt"
