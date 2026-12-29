export ENGINE_LAB="$HOME/Projects/learning/inference-lab/engine-lab"
site_dir="$ENGINE_LAB/.venv-metal313/lib/python3.13/site-packages"
vllm_dir="$site_dir/vllm"
metal_dir="$site_dir/vllm_metal"

grep -nF 'LLMEngine.from_engine_args' "$vllm_dir/entrypoints/llm.py"
grep -nE 'make_client\(|asyncio_mode=False|VLLM_ENABLE_V1_MULTIPROCESSING' "$vllm_dir/v1/engine/llm_engine.py"
sed -n '142,150p' "$vllm_dir/v1/engine/core_client.py"
