cat > "$SR_LAB_DIR/config.workbook.yaml" <<'YAML'
version: v0.3
listeners:
  - name: http-8899
    address: 127.0.0.1
    port: 8899
    timeout: 300s
providers:
  defaults:
    model: gemini-lab
  models:
    - name: gemini-lab
      provider_model_id: gemini-2.5-flash-lite
      api_format: openai
      backend_refs:
        - name: primary
          provider: gemini
          base_url: https://generativelanguage.googleapis.com/v1beta/openai
          api_key_env: GOOGLE_API_KEY
          weight: 100
routing:
  modelCards:
    - name: gemini-lab
  decisions:
    - name: default-route
      description: Send every lab request to the Gemini backend.
      priority: 100
      rules:
        operator: AND
        conditions: []
      modelRefs:
        - model: gemini-lab
          use_reasoning: false
global:
  services:
    management_api:
      bind_address: 0.0.0.0
      port: 8080
    response_api:
      enabled: true
      store_backend: redis
YAML

sr_cli config validate --config "$SR_LAB_DIR/config.workbook.yaml"
