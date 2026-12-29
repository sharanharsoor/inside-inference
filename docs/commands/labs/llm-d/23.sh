umask 077
export CLUSTER="pool-$(date +%s)"
export CTX="kind-$CLUSTER"
export KUBECONFIG="$(mktemp -d "$PHASE8/bench-XXXXXX")/config"
export NS="demo-pool"
export LLMDBENCH_WORKSPACE="$PHASE8/bench-results-$CLUSTER"
"$PHASE8/bin/kind" create cluster --name "$CLUSTER" --kubeconfig "$KUBECONFIG" --wait 180s
"$LAB_KUBECTL" --context "$CTX" get nodes -L kubernetes.io/arch
./install.sh
source .venv/bin/activate
llmdbenchmark --help
bench_lab() {
  test -n "$KUBECONFIG" && test -f "$KUBECONFIG" &&
    test "$("$LAB_KUBECTL" config current-context)" = "$CTX" &&
    llmdbenchmark --spec cicd/kind "$@"
}
bench_lab --dry-run standup -p "$NS"
