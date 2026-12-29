export GOWORK=off
git clone --filter=blob:none --no-checkout \
  https://github.com/vllm-project/semantic-router.git "$RUN/source" &&
git -C "$RUN/source" worktree add --detach "$RUN/release" \
  6573123715e214a9eaa3ad23372ee5157411e519 &&
git -C "$RUN/source" worktree add --detach "$RUN/later" \
  5b37ea275876c0e27333bca54d1b773b740d9937
