if [ ! -d "$ENGINE_LAB/src/vllm/.git" ]; then
  git clone --filter=blob:none https://github.com/vllm-project/vllm.git "$ENGINE_LAB/src/vllm"
fi
if [ ! -d "$ENGINE_LAB/src/vllm-metal/.git" ]; then
  git clone --filter=blob:none https://github.com/vllm-project/vllm-metal.git "$ENGINE_LAB/src/vllm-metal"
fi
git -C "$ENGINE_LAB/src/vllm" rev-parse HEAD > "$ENGINE_LAB/evidence/vllm-study-sha.txt"
git -C "$ENGINE_LAB/src/vllm-metal" rev-parse HEAD > "$ENGINE_LAB/evidence/metal-installer-sha.txt"
git -C "$ENGINE_LAB/src/vllm" switch --detach "$(cat "$ENGINE_LAB/evidence/vllm-study-sha.txt")"
git -C "$ENGINE_LAB/src/vllm-metal" switch --detach "$(cat "$ENGINE_LAB/evidence/metal-installer-sha.txt")"
