"$VLLM_PYTHON" - <<'PY' | tee "$ENGINE_LAB/evidence/kv/memory-estimate.json"
import json
import os
from pathlib import Path
c = json.loads((Path(os.environ['MODEL_DIR']) / 'config.json').read_text())
c = c.get('text_config', c)
if c.get('use_sliding_window') or any('sliding' in x for x in c.get('layer_types', [])):
    raise SystemExit('STOP: this calculator assumes dense full attention at every layer.')
layers = c['num_hidden_layers']
q_heads = c['num_attention_heads']
kv_heads = c.get('num_key_value_heads', q_heads)
head_dim = c.get('head_dim', c['hidden_size'] // q_heads)
bytes_per_element = 2  # Assumption: FP16/BF16 KV. Verify the server log.
per_token = 2 * layers * kv_heads * head_dim * bytes_per_element
print(json.dumps({'layers': layers, 'query_heads': q_heads, 'kv_heads': kv_heads,
    'head_dim': head_dim, 'assumed_kv_bytes_per_element': bytes_per_element,
    'kv_bytes_per_token_per_sequence': per_token,
    'kv_MiB_2048_tokens_one_sequence': per_token * 2048 / 1024**2,
    'kv_MiB_2048_tokens_four_sequences_no_sharing': per_token * 2048 * 4 / 1024**2}, indent=2))
PY
