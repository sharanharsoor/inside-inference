export BOOK="$PWD/lab/inference-learning-workbook"
export TOOLS6="$BOOK/assets/phase-06"
export S6="$(mktemp -d "$HOME/sglang-lab.XXXXXXXX")"
export R6="$S6/results" SG="$S6/.venv/bin/python"
export SRT="$S6/src/python/sglang/srt"
mkdir -p "$R6"
printf 'Working directory %s\n' "$S6"
git clone --depth 1 --branch v1.0.1 --single-branch \
  https://github.com/sgl-project/sglang.git "$S6/src"
git -C "$S6/src" rev-parse HEAD
test "$(git -C "$S6/src" rev-parse HEAD)" = 48602b700b00aab999a28a1925c8012bec4c604a
