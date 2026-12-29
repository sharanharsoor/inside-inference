"$LAB_KUBECTL" --context "$CTX" -n "$NS" get pods,deployments,services,pvc > "$E8/final-pool.txt"
bench_lab teardown -p "$NS"
test "$("$LAB_KUBECTL" config current-context)" = "$CTX" &&
  "$PHASE8/bin/kind" delete cluster --name "$CLUSTER" --kubeconfig "$KUBECONFIG"
