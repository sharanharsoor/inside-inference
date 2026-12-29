git -C "$S6/src" apply --check "$TOOLS6/darwin-single-cpu.patch"
git -C "$S6/src" apply "$TOOLS6/darwin-single-cpu.patch"
git -C "$S6/src" diff --stat
git -C "$S6/src" diff --exit-code HEAD -- python/sglang/srt/mem_cache/radix_cache.py
export SGLANG_USE_CPU_ENGINE=1 SGLANG_USE_MLX=0 GLOO_SOCKET_IFNAME=lo0
export PHASE6_MODEL="$S6/qwen05"
unset HF_HUB_OFFLINE
"$SG" "$BOOK/assets/engine-labs/model_snapshot.py" \
  --repo Qwen/Qwen2.5-0.5B-Instruct \
  --revision 7ae557604adf67be50417f59c2c2f167def9a775 \
  --output "$PHASE6_MODEL" --manifest "$R6/model.json"
shasum -a 256 "$PHASE6_MODEL/model.safetensors"
export HF_HUB_OFFLINE=1
