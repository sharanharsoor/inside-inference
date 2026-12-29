export BOOK="$PWD"
export TOOLS6="$BOOK/assets/phase-06"
export S6="$HOME/Projects/learning/inference-lab/sglang-v101"
export REV6=48602b700b00aab999a28a1925c8012bec4c604a
mkdir -p "$S6/results"
export R6="$S6/results"
git clone --depth 1 --branch v1.0.1 --single-branch \
  https://github.com/sgl-project/sglang.git "$S6/src"
git -C "$S6/src" rev-parse HEAD
test "$(git -C "$S6/src" rev-parse HEAD)" = "$REV6"
