sr_cli config envoy --config "$SR_LAB_DIR/config.workbook.yaml" \
  > "$SR_EVIDENCE/envoy.preview.yaml"
grep -nE 'ext_proc|cluster_name:|address:|port_value:|sni:|substitution:' \
  "$SR_EVIDENCE/envoy.preview.yaml"
