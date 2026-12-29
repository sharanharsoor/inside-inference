export SGLANG_USE_CPU_ENGINE=1 SGLANG_USE_MLX=0 GLOO_SOCKET_IFNAME=lo0
export HF_HUB_OFFLINE=1
"$SG" -B "$TOOLS6/radix_walk.py" --output "$R6/radix.json"
"$SG" -B "$TOOLS6/attention_shape.py" --output "$R6/attention-shape.json"
