if [ -d "${PHASE0_EVIDENCE:-}" ]; then
  cat > "$PHASE0_EVIDENCE/my-port-ledger.md" <<'MD'
# My system passport

Use case: understand one support-assistant request through a local gateway.
Evidence basis: supplied inventory/health on 1 December and image inspection on 2 December 2026.

- App entrance: 127.0.0.1:8899 -> Envoy container port 8899.
- Management: 127.0.0.1:8080 -> Router port 8080; health answered HTTP 200 on 1 December.
- Metrics publication: 127.0.0.1:9190 -> Router port 9190; contents not checked here.
- Policy channel: Router port 50051; mounted proxy configuration and correlated runtime activity are examined in Phase 1.
- Redis publication: 127.0.0.1:6379 -> Redis port 6379; response-store consumer previously verified, fresh retention untested.
- Dashboard: absent from the named minimal stack; old unprefixed Dashboard stopped.
- Networks: Router on app/data; Envoy on app; Redis on data.
- Images: Router v0.4.0, Envoy v1.35.3, Linux ARM64. Full identities in image-provenance.txt; source revision labels absent.
- CLI: isolated sr-from-scratch venv, earlier reported 0.4.0; preserve the current version capture.

Conclusion: an active container, a published address, management health and model generation are separate claims.
Next question: does the model answer now, directly and then through the gateway?
MD
  cat "$PHASE0_EVIDENCE/my-port-ledger.md"
else
  printf '%s\n' 'Use your existing Phase 0 evidence directory before writing the passport.'
fi
