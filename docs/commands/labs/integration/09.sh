cat > "$PHASE9/router/config.local-engine.yaml" <<'YAML'
version: v0.3
listeners:
  - name: capstone-http
    address: 127.0.0.1
    port: 8899
    timeout: 120s
providers:
  defaults:
    model: local-engine-lab
  models:
    - name: local-engine-lab
      provider_model_id: lab-engine
      api_format: openai
      backend_refs:
        - name: local-engine
          provider: vllm
          endpoint: host.docker.internal:8010
          protocol: http
          weight: 100
routing:
  modelCards:
    - name: local-engine-lab
  decisions:
    - name: local-default
      description: Send this capstone's requests to the local real engine.
      priority: 100
      rules:
        operator: AND
        conditions: []
      modelRefs:
        - model: local-engine-lab
          use_reasoning: false
YAML

"$SR_CLI" config validate --config "$PHASE9/router/config.local-engine.yaml"
