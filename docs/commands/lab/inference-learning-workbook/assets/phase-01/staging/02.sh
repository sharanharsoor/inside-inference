umask 077
export LATEST="$(mktemp -d "$HOME/staging-check.XXXXXXXX")"
export XDG_STATE_HOME="$LATEST/state" XDG_CACHE_HOME="$LATEST/cache"
export VLLM_SR_STACK_NAME=staging-lab VLLM_SR_PORT_OFFSET=390
mkdir -p "$LATEST/router" "$LATEST/parent" "$LATEST/fixed" "$XDG_STATE_HOME" "$XDG_CACHE_HOME"
for side in parent fixed; do
  rev=04befaf86c4954c98b43ef9ef0408cce857d6b78
  if [ "$side" = fixed ]; then rev=b7f9e3584b4852011d3fabfcf0c895ec302d1919; fi
  git -C "$APPLY_REPOSITORY" archive "$rev" config src/vllm-sr \
    src/semantic-router/pkg/configschema/router-config-v0.3.schema.json \
    src/model-runtime/vllm_srun/registry | tar xf - -C "$LATEST/$side"
done
cd "$LATEST/router" || exit 1
cp "$BOOK/assets/phase-01"/retention-808?.yaml .
staging_cli() {
  PYTHONPATH="$LATEST/fixed/src/vllm-sr" "$STAGE_PY" -Bc 'from cli.main import main; main()' "$@"
}
staging_cli serve --config "$PWD/retention-8081.yaml" --replace-active-config \
  --target docker --container-runtime docker --gateway extproc --minimal \
  --router-image ghcr.io/vllm-project/semantic-router/vllm-sr:v0.4.0 \
  --envoy-image envoyproxy/envoy:v1.35.3 --image-pull-policy never
