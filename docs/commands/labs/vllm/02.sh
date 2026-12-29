if [ ! -e "$ENGINE_LAB/src/vllm" ]; then
  git clone --filter=blob:none https://github.com/vllm-project/vllm.git "$ENGINE_LAB/src/vllm"
fi
if [ ! -e "$ENGINE_LAB/src/vllm-metal" ]; then
  git clone --filter=blob:none https://github.com/vllm-project/vllm-metal.git "$ENGINE_LAB/src/vllm-metal"
fi
git -C "$ENGINE_LAB/src/vllm" rev-parse HEAD \
  | tee "$ENGINE_LAB/evidence/vllm-study-sha.txt"
git -C "$ENGINE_LAB/src/vllm-metal" rev-parse HEAD \
  | tee "$ENGINE_LAB/evidence/metal-study-sha.txt"
