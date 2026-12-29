export BENCH="$PHASE8/llm-d-benchmark"
git clone --depth 1 https://github.com/llm-d/llm-d-benchmark.git "$BENCH"
git -C "$BENCH" rev-parse HEAD > "$E8/benchmark-revision.txt"
cd "$BENCH"
sed -n '1,209p' docs/quickstart.md
sed -n '1,220p' config/scenarios/cicd/kind.yaml
sed -n '1,245p' install.sh
