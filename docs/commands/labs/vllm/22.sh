sed -n '1030,1079p' "$vllm_dir/v1/engine/core_client.py" | grep -E 'recv_multipart|put_nowait\(outputs\)|Thread\(|outputs_queue.get\('
grep -nE 'engine_core\.get_output\(|output_processor\.process_outputs\(' "$vllm_dir/v1/engine/llm_engine.py"
sed -n '610,615p' "$vllm_dir/entrypoints/common/offline.py"
