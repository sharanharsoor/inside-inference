"$SR_CLI" config envoy --config "$SR_LAB_DIR/config.workbook.yaml" \
  > "$SR_LAB_DIR/envoy.preview.yaml"
grep -nE 'ext_proc|cluster_name:|address:|port_value:|sni:' \
  "$SR_LAB_DIR/envoy.preview.yaml"
