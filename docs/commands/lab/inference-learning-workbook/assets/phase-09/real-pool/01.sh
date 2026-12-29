export P9="$BOOK/assets/phase-09"
export CPU_MODEL="$QWEN_HF"
export POOL_STATE="$PWD/pool-state"
docker pull python:3.11-slim
docker pull envoyproxy/envoy:v1.35.3
docker pull ghcr.io/llm-d/llm-d-router-endpoint-picker:v1.0.0
docker pull vllm/vllm-openai-cpu:v0.35.0
bash "$P9/replica_pool.sh"
cp "$P9/pool-route.yaml" .
lab_router_start pool-route.yaml
python3 -B "$P9/pool_trial.py" pool-real.json
