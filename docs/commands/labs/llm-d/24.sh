bench_lab standup -p "$NS" --skip-smoketest
"$LAB_KUBECTL" --context "$CTX" -n "$NS" get pods,deployments,services,pvc
"$LAB_KUBECTL" --context "$CTX" api-resources | grep -Ei 'inferencepool|gateway|httproute|scaledobject'
bench_lab smoketest -p "$NS"
bench_lab run -p "$NS" -l inference-perf -w sanity_random.yaml
