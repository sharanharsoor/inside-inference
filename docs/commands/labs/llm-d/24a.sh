pool_read() {
  test -n "$KUBECONFIG" && test -f "$KUBECONFIG" &&
    test "$("$LAB_KUBECTL" config current-context)" = "$CTX" &&
    "$LAB_KUBECTL" --context "$CTX" -n "$NS" get "$@"
}
pool_read httproutes.gateway.networking.k8s.io -o yaml
pool_read inferencepools.inference.networking.k8s.io -o yaml
pool_read pods -o wide --show-labels
