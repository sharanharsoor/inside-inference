vllm_lines "$core" '274,276p;720,728p;734,736p'
vllm_lines "$v1/executor/uniproc_executor.py" '119,127p'
grep -nF 'run_method(self.driver_worker' "$v1/executor/uniproc_executor.py"
grep -nF 'return self.worker.execute_model' "$v1/worker/worker_base.py"
vllm_lines "$metal/worker.py" '346,348p;357,363p'
