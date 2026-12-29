vllm_dir="$HOME/Projects/learning/inference-lab/engine-lab/.venv-metal313/lib/python3.13/site-packages/vllm"
grep -nE 'def chat\(|return self\._run_chat\(' "$vllm_dir/entrypoints/llm.py"
grep -nE 'renderer\.render_chat\(|self\._add_chat_requests\(|self\.llm_engine\.add_request\(' "$vllm_dir/entrypoints/common/offline.py"
sed -n '1551,1575p' "$vllm_dir/renderers/base.py" | grep -E 'render_messages|tokenize_prompts|process_for_engine'
grep -nF 'self.engine_core.add_request(request)' "$vllm_dir/v1/engine/llm_engine.py"
sed -n '1102,1105p' "$vllm_dir/v1/engine/core_client.py"
sed -n '1082,1089p' "$vllm_dir/v1/engine/core_client.py"
