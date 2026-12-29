## When is a saved change actually live?

A support operator updates a router and reads “unchanged” on the second attempt. Can they switch the health monitor to the new port yet? Test three different things. The saved document tells us what would start next. The pending record tells us whether activation is outstanding. The listener tells us where an operator can reach the running process.

### An actual configuration change

We ran the [paired experiment](live_staging.py) on an isolated Docker stack. Two source exports shared one running router, one endpoint and the same candidate. The image ID begins `f6037c06796d`, matching the original v0.4.0 router. The CLI came from two later source revisions. The port offset of 390 publishes internal 8081 on host 8471, and internal 8080 on 8470. These numbers avoid the original stack.

| Action | CLI result | Saved internal port | Pending next start | Host answering health |
|---|---|---:|---|---|
| Start using the newer CLI | Running | 8081 | No | 8471 |
| Apply with parent `04befaf8` | Exit 1, remote deployment guidance | 8081 | No | 8471 |
| Apply with fix `b7f9e358` | Exit 0, restart required | 8080 | Yes, origin CLI | 8471 |
| Repeat identical fixed apply | Exit 0, unchanged | 8080 | Yes | 8471 |
| Serve the saved candidate without forcing replacement | Running | 8080 | No | 8470 |

[Inspect all five snapshots](../../../inference-results/phase01/live-staging.json). Compare the Docker bindings with the two health probes. At each step only one port returned 200. The other connection was refused. The status command from the newer CLI followed the running listener.

**Why the repeat matters.** The first checker expected the second apply to return the same restart message. The live reply instead said `unchanged`. We preserved the check on the pending receipt and repeated the test from the initial state with separate assertions about the stored and active ports. A repeated plan can see a matching document while the running listener still needs a restart.

**What triggered the restart?** Both CLI revisions encountered a tracing configuration change reported by this router. The configuration files differ in the management port, but the newer CLI and the older router also handled generated configuration. The trace demonstrates local targeting and staging during a real restart requirement. It cannot attribute that requirement solely to a port change. The [isolated tests](receipts.md#two-fixes-two-different-questions) separately control the error and exercise multiple port offsets. The live control checks management behavior. The [seven-call experiment](receipts.md) tests actual user traffic.

### Replay in a new directory

Use a source clone with both revisions, a Python with the CLI dependencies, and the two cached Docker images from Phase 1. Set `BOOK` to this workbook. Set `APPLY_REPOSITORY` to the clone and `STAGE_PY` to the Python executable using absolute paths. The runtime in this experiment was Python 3.12. The helper expects the stack name below. Reserve it only for this experiment. Check for port conflicts and existing names before proceeding. Keep the generated private directory outside the workbook.

```bash
docker ps -a --filter name=staging-lab- --format '{{.Names}}'
for port in 8470 8471 9289 9580 50441 6769; do
  lsof -nP -iTCP:"$port" -sTCP:LISTEN || true
done
```

If the names and ports are unused, run the following in a new terminal with the three variables defined. Use `bash` or `zsh`. This procedure exports two trees without switching your checkout.

```bash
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
```

Once the isolated stack answers on port 8471, run the test once. It submits real changes and restarts the disposable stack. Stop only that named lab when finished, including after a failed assertion. Read `$LATEST/live-staging.json` for the snapshots collected before any failure.

```bash
"$STAGE_PY" -B "$BOOK/assets/phase-01/live_staging.py"
staging_cli stop
```
