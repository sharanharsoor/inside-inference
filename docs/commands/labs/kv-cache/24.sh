python3 - "$HANDOFF/roundtrip.json" <<'PY'
import json, sys
report = json.load(open(sys.argv[1]))
writer, reader = report["writer"], report["reader"]
print("Writer and reader PIDs", writer["writer_pid"], reader["reader_pid"])
print("Writer exited first", report["writer_exited_before_reader_launch"])
print("Bytes in tensors and file", writer["tensor_payload_bytes"], writer["safetensors_file_bytes"])
print("Rejected controls", reader["rejected_controls"])
print("step  KV before  fresh  KV after  reference  selected token ID")
for row in reader["trace"]:
    print(row["step"], row["cached_before"], row["new_input_positions"],
          row["cached_after"], row["reference_positions"], row["selected_id"], sep="\t")
print("Identical token IDs", reader["restored_ids"] == reader["reference_ids"])
print("Largest logit gap", reader["max_abs_logit_difference"])
print("Text", reader["decoded_text"])
PY
