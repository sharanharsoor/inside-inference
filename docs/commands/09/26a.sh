git -C "$RUN/source" worktree add --detach "$RUN/usage" \
  8494d7fda50eeff07d4a28631399b945b6628f88 &&
python3 -B tools/replay_usage.py "$RUN/usage"
