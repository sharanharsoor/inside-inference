"$LAB_KUBECTL" --context "$CTX" -n "$NS" get hpa
"$LAB_KUBECTL" --context "$CTX" -n "$NS" get deployments \
  -o 'custom-columns=NAME:.metadata.name,DESIRED:.spec.replicas,READY:.status.readyReplicas'
"$LAB_KUBECTL" --context "$CTX" api-resources | grep -Ei 'inferencepool|scaledobject|scaledjob'
