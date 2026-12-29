curl --silent --show-error --include --max-time 10 http://127.0.0.1:8080/health
sr_cli config plan --config "$SR_LAB_DIR/config.workbook.yaml" \
  --endpoint http://127.0.0.1:8080 --mode merge
