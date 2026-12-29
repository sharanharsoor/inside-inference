# My observed port ledger

Recorded: 2 December 2026.
Port mappings and service inventory were observed on 1 December.

- Traffic:
  127.0.0.1:8899 -> sr-learning-vllm-sr-envoy-container:8899

- Management:
  127.0.0.1:8080 -> sr-learning-vllm-sr-router-container:8080
  GET /health returned HTTP 200 on 1 December.

- Metrics:
  127.0.0.1:9190 -> sr-learning-vllm-sr-router-container:9190
  Publication observed; metrics content not checked in this run.

- External processing:
  Router container port 50051.
  Published on the host as 127.0.0.1:50051.
  Envoy's current configured destination will be rechecked in Phase 1.

- Redis:
  127.0.0.1:6379 -> sr-learning-vllm-sr-redis:6379
  Responses API storage was previously configured to use
  sr-learning-vllm-sr-redis:6379.
  Fresh response retention has not been verified.

- Dashboard:
  No Dashboard container in the current named minimal stack.
  The older unprefixed Dashboard container is stopped.

- CLI:
  Isolated CLI previously reported version 0.4.0.
  Recheck the current executable/version in Phase 1.

- Router image:
  ghcr.io/vllm-project/semantic-router/vllm-sr:v0.4.0
  Platform: linux/arm64
  Digest: sha256:f6037c06796d6b6f678b2289b4fd618c6fa22b1487b276241f9382f9557ac690
  Source revision label: not-recorded

- Envoy image:
  envoyproxy/envoy:v1.35.3
  Platform: linux/arm64
  Digest: sha256:4d496918618a7ebd6c71ae8285e31ebff092f3a0a5ad642d50decf4a54eb2456
  Source revision label: not-recorded

- What I have not verified in this run:
  Current Gemini access and end-to-end generation.
  Fresh Responses API retention and conversation continuation.
  Response-cache hits or inference-engine KV reuse.
  Source commits corresponding to these images.
