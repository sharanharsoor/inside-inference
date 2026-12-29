python3 -B "$P9/picker_fault.py" picker-fault.json
docker logs deep-lab-vllm-sr-router-container 2>&1 | grep '"msg":"routing_decision"'
"$SR_CLI" stop
bash "$P9/pool_stop.sh"
