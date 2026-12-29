cat > "$PHASE3/inspect_forward.py" <<'PY'
import json
import os
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

root = Path(os.environ["PHASE3"])
torch.set_num_threads(4)
torch.manual_seed(7)
tokenizer = AutoTokenizer.from_pretrained(root / "model", local_files_only=True, trust_remote_code=False)
model = AutoModelForCausalLM.from_pretrained(
    root / "model", local_files_only=True, trust_remote_code=False,
    dtype=torch.float32, attn_implementation="eager").to("cpu").eval()
messages = [{"role": "user", "content": "The capital of France is"}]
input_ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                          return_tensors="pt", return_dict=False)
projection_shapes = {}
def capture(name):
    def hook(module, inputs, output):
        projection_shapes[name] = list(output.shape)
    return hook
attention = model.model.layers[0].self_attn
hooks = [getattr(attention, name).register_forward_hook(capture(name))
         for name in ("q_proj", "k_proj", "v_proj")]
with torch.inference_mode():
    output = model(input_ids=input_ids, use_cache=True,
                   output_hidden_states=True, output_attentions=True)
for hook in hooks:
    hook.remove()
probabilities = output.logits[0, -1].softmax(dim=-1)
values, indices = probabilities.topk(5)
top = [{"id": int(index), "text": tokenizer.decode([int(index)]), "probability": float(value)}
       for index, value in zip(indices, values)]
cache = output.past_key_values
first_layer = cache.layers[0]
summary = {
    "input_ids_shape": list(input_ids.shape), "logits_shape": list(output.logits.shape),
    "hidden_state_shape": list(output.hidden_states[-1].shape),
    "projection_shapes_before_head_reshape": projection_shapes,
    "first_layer_attention_shape": list(output.attentions[0].shape),
    "first_layer_K_shape": list(first_layer.keys.shape),
    "first_layer_V_shape": list(first_layer.values.shape),
    "query_heads": model.config.num_attention_heads,
    "kv_heads": model.config.num_key_value_heads,
    "layers": model.config.num_hidden_layers,
    "cache_prompt_length": cache.get_seq_length(), "top_next_tokens": top,
}
next_id = output.logits[:, -1, :].argmax(dim=-1, keepdim=True)
extended_ids = torch.cat([input_ids, next_id], dim=-1)
with torch.inference_mode():
    incremental = model(input_ids=next_id, past_key_values=cache,
                        attention_mask=torch.ones_like(extended_ids), use_cache=True)
    recomputed = model(input_ids=extended_ids, use_cache=False)
torch.testing.assert_close(incremental.logits[:, -1], recomputed.logits[:, -1], atol=1e-4, rtol=1e-4)
summary["cache_after_one_decode_forward"] = cache.get_seq_length()
summary["greedy_first_token"] = tokenizer.decode(next_id[0])
summary["cached_vs_full_last_logits_close"] = True
summary["parameter_tensor_bytes"] = sum(p.numel() * p.element_size() for p in model.parameters())
summary["live_logical_kv_tensor_bytes"] = sum(
    layer.keys.numel() * layer.keys.element_size() + layer.values.numel() * layer.values.element_size()
    for layer in cache.layers)
print(json.dumps(summary, indent=2))
(root / "evidence" / "forward-pass.json").write_text(json.dumps(summary, indent=2))
with torch.inference_mode():
    greedy = model.generate(input_ids, max_new_tokens=24, do_sample=False,
                            pad_token_id=tokenizer.eos_token_id)
    sampled = model.generate(input_ids, max_new_tokens=24, do_sample=True,
                             temperature=0.8, top_p=0.9, pad_token_id=tokenizer.eos_token_id)
print("GREEDY:", tokenizer.decode(greedy[0, input_ids.shape[1]:], skip_special_tokens=True))
print("SAMPLED:", tokenizer.decode(sampled[0, input_ids.shape[1]:], skip_special_tokens=True))
PY
"$PHASE3/.venv/bin/python" -m py_compile "$PHASE3/inspect_forward.py"
"$PHASE3/.venv/bin/python" "$PHASE3/inspect_forward.py"
