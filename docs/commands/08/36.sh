export LAB_KUBECTL="$PHASE8/bin/kubectl"
KUBECONFIG=/dev/null "$LAB_KUBECTL" kustomize "$P8/base" > "$E8/base.yaml" &&
KUBECONFIG=/dev/null "$LAB_KUBECTL" kustomize "$P8/broken" > "$E8/broken.yaml" &&
diff -u "$E8/base.yaml" "$E8/broken.yaml"
