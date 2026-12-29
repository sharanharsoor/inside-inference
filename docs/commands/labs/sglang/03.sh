export SRT="$S6/src/python/sglang/srt"
sed -n '1963,1986p' "$SRT/entrypoints/http_server.py"
sed -n '266,285p' "$SRT/entrypoints/engine.py"
grep -nE 'def (handle_generate_request|get_next_batch_to_run|run_batch)' "$SRT/managers/scheduler.py"
grep -nE 'def (match_prefix|insert|evict|inc_lock_ref|dec_lock_ref|_split_node)' "$SRT/mem_cache/radix_cache.py"
grep -nE 'class (TokenizerManager|DetokenizerManager|ModelRunner|MlxModelRunner|MlxTpModelWorker)' \
  "$SRT/managers/tokenizer_manager.py" "$SRT/managers/detokenizer_manager.py" \
  "$SRT/model_executor/model_runner.py" "$SRT/hardware_backend/mlx/"*.py
