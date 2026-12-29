cp examples/first-gateway.yaml "$SR_LAB_DIR/config.workbook.yaml"
cat "$SR_LAB_DIR/config.workbook.yaml"
"$SR_CLI" config validate --config "$SR_LAB_DIR/config.workbook.yaml"
