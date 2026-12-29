export VLLM_SR_STACK_NAME=deep-lab VLLM_SR_PORT_OFFSET=300
export POOL_STATE="$RUN/pool-state"
mkdir "$RUN/pool" && cd "$RUN/pool" &&
cp "$P9/pool-route.yaml" . &&
bash "$P9/replica_pool.sh" &&
start_lab_gateway pool-route.yaml
