# Should we file a bug for the 502?

A generated answer reached the old gateway, which then returned HTTP 502. If we send that error straight to the maintainers, we may be asking them to fix something they have already fixed. Make a minimal test that fits in two source checkouts.

## Narrow the claim

The [live trace](../../../inference-results/phase09/trace.json) identified a specific nested response member. The compatibility adapter let the rest of the capstone run. To decide whether the symptom survived, we replayed the same six synthetic, non-streaming chat responses through each revision's public `NewBuiltinEngine().TranslateResponse` with its default policy. Input and output wire formats were both OpenAI Chat. These unit-level probes use a fixed response with the answer `Blue.` and 39 total tokens. No generation is involved in the replay.

| One difference in the input | [Release source](../../../inference-results/phase09/codec-release.json) | [Later source](../../../inference-results/phase09/codec-target-main.json) |
|---|---|---|
| No optional extension | Accepted | Accepted |
| `weight_versions: null` in the choice | Rejected | Accepted, member removed |
| Same field populated with a version array | Rejected | Accepted, member removed |
| An arbitrary field named `example_unknown_probe` | Rejected | Accepted, field present in output |
| The message is the number 42 | Rejected | Rejected |
| The message is 42 and the extension is null | Rejected | Rejected |

For both forms of `weight_versions`, the later codec preserved the assistant text, finish reason and usage. Check the arbitrary control before generalizing. The later default policy treats this server field differently from the arbitrary field. Both revisions rejected malformed message shapes, even when the optional member was absent. This is why we include a negative control that the newer implementation should still reject.

### Follow the evidence upstream

1. The source for [v0.4.0](https://github.com/vllm-project/semantic-router/tree/6573123715e214a9eaa3ad23372ee5157411e519) and the original installed image gave consistent results on this field. The image has its own digest. That agreement alone cannot establish its build revision.
2. Searches for `weight_versions`, `weight versions chat` and `non-canonical field` led to [issue 6279](https://github.com/vllm-project/semantic-router/issues/6279) and [merged change 6280](https://github.com/vllm-project/semantic-router/pull/6280). [Change 6978](https://github.com/vllm-project/semantic-router/pull/6978) also discusses which model-server fields belong in the final output.
3. In [the 29 December source snapshot](https://github.com/vllm-project/semantic-router/blob/5b37ea275876c0e27333bca54d1b773b740d9937/src/semantic-router/pkg/protocolcodec/codec_openai_chat_response_wire.go#L152), the wire type lists this field. [The output rules](https://github.com/vllm-project/semantic-router/blob/5b37ea275876c0e27333bca54d1b773b740d9937/src/semantic-router/pkg/protocolcodec/chat_server_fields.go#L18) also list it. We ran [the upstream provider tests](https://github.com/vllm-project/semantic-router/blob/5b37ea275876c0e27333bca54d1b773b740d9937/src/semantic-router/pkg/protocolcodec/vllm_serving_metadata_test.go) in that checkout. All 11 reply fixtures and 11 streaming fixtures [passed](../../../inference-results/phase09/provider-tests.txt).
4. The [contribution rules we read](https://github.com/vllm-project/semantic-router/blob/5b37ea275876c0e27333bca54d1b773b740d9937/CONTRIBUTING.md#L36) require prior acceptance and one owning workgroup for nontrivial changes. The tested field already has a fix and coverage. **Do not open a duplicate for this reproduction.** No issue, comment or pull request was submitted.

The working combination for the live CPU pool still used the old release with the narrowly scoped adapter. We did not rebuild that pool with the newer router. Before removing the adapter from another installation, replay the direct and gateway checks using that installation's specific image and policy.

## Repeat the comparison

Use Go with the version supported by the pinned module and a clean workspace. We ran Go 1.27.2. Set `BOOK` to the workbook path. The commands below use a temporary clone and two detached worktrees. The direct probes are outside the repository, so these tests do not edit the source. A network connection is needed for Git and uncached Go dependencies.

```bash
export CODEC_LAB="$(mktemp -d "$HOME/codec-replay.XXXXXXXX")"
export GOWORK=off
git clone --filter=blob:none --no-checkout \
  https://github.com/vllm-project/semantic-router.git "$CODEC_LAB/repository"
git -C "$CODEC_LAB/repository" worktree add --detach "$CODEC_LAB/release" \
  6573123715e214a9eaa3ad23372ee5157411e519
git -C "$CODEC_LAB/repository" worktree add --detach "$CODEC_LAB/target-main" \
  5b37ea275876c0e27333bca54d1b773b740d9937
for version in release target-main; do
  (
    cd "$CODEC_LAB/$version/src/semantic-router" || exit 1
    go run -mod=readonly "$BOOK/assets/phase-09/codec_probe.go" "$(git rev-parse HEAD)"
  ) > "$CODEC_LAB/codec-$version.json" || break
done
(
  cd "$CODEC_LAB/target-main/src/semantic-router" || exit 1
  go test -mod=readonly ./pkg/protocolcodec -count=1 \
    -run '^TestVLLM(RepliesDecode|StreamsTranslateToEveryClient)$' -v
)
```

Inspect [the complete probe](codec_probe.go) before interpreting the outputs. The local run used two sparse checkouts of these same revisions. A match on this table cannot certify every backend, protocol pair, runtime policy or release.
