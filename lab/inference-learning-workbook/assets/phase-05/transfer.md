### Can a second process continue after the first one exits?

Imagine a reader has already processed a long document. Its worker exits. A replacement worker has the same model weights and receives the same prompt. Must it read the document again?

In the earlier [automatic prefix caching experiment](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/), a running engine looked up its own retained KV blocks. Those in-memory blocks disappear with the process that owns them. This experiment gives the replacement process a different source of state. We explicitly save the keys and values to a local file before the first process exits.

We return to the 38-token hash-table chat from Phase 3. SmolLM2 runs on CPU, so the experiment needs no server or accelerator. Keep one token in reserve.

```text
Writer                                 Reader
prompt positions 0 through 36          same model, fresh Python process
       |                                            |
       v                                            |
prefill 37 positions                                |
       |                                            |
       +--> 30 K tensors + 30 V tensors             |
                  |                                 |
                  v                                 v
           Safetensors file -----------------> rebuild DynamicCache
           + identity manifest                 supply position 37
                                                    |
writer exits before reader starts                   v
                                               predict A, then hash, ...
```

**Why leave out position 37?** The cache contains the attention state for earlier positions. It does not contain the final vocabulary scores. Holding back one prompt token gives the receiver an input whose forward pass produces the scores for the first answer token. No answer token crosses the boundary. This is one deliberate handoff design. Other protocols can send a sampled first token alongside a fully populated prompt cache.

#### Run the handoff

Open a terminal in the workbook root containing `assets/`. The script uses the local Phase 3 Python environment, checkpoint and tokenizer evidence. It checks the prompt against the original token IDs. A new directory on every run prevents mixing results.

```bash
export WORKBOOK="$PWD"
export LEARN_ROOT="$HOME/Projects/learning/inference-lab"
export PHASE3="$LEARN_ROOT/inference-foundations"
mkdir -p "$LEARN_ROOT/engine-lab/evidence/kv"
export HANDOFF="$(mktemp -d "$LEARN_ROOT/engine-lab/evidence/kv/transfer-XXXXXX")"
HF_HUB_OFFLINE=1 "$PHASE3/.venv/bin/python" -B "$WORKBOOK/assets/phase-05/transfer.py" \
  --phase3 "$PHASE3" --out "$HANDOFF"
```

The parent launches the writer and waits for a clean exit before launching the reader. The two child processes load the same local weights independently. The reader reconstructs a [Transformers cache](https://huggingface.co/docs/transformers/en/cache_explanation) from the [Safetensors file](https://huggingface.co/docs/safetensors/en/api/torch), consumes one fresh position at a time and checks each prediction against a separate full-prefix calculation. The script removes its temporary tensor bundle and keeps the report.

```bash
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
```

#### Read the evidence in order

1. **Check the process boundary.** The recorded run used writer PID 869 and reader PID 898. Your IDs will differ. The launch order matters more than the numbers. The writer had already exited, so its Python objects were unavailable to the reader.
2. **Count the payload.** Each K or V tensor had shape `[1, 3, 37, 64]`. With 30 layers and four-byte float32 elements, the payload was `2 × 30 × 3 × 37 × 64 × 4 = 1,704,960` bytes. The file was 1,709,792 bytes, including 4,832 bytes for its header and length. The separate manifest was 1,358 bytes in this run. These are SmolLM2 tensors. The earlier Qwen experiment used a different architecture and element width.
3. **Inspect step one.** The restored path began with 37 positions. It supplied the withheld token, ID 198, reached 38 cached positions and selected ID 49, `A`. The reference recomputed all 38 prompt positions.
4. **Inspect step two.** The reader fed `A` into the cache, reached 39 positions and selected ` hash`. The independent reference took all 39 input positions.
5. **Check the entire continuation.** All 12 greedy token IDs matched. Every step's vocabulary scores passed a floating-point comparison with absolute and relative tolerances of 0.0001. The largest absolute difference was about 0.000083. The text ended at the 12-token cap.

| Step | Restored KV before | Fresh positions | KV after | Full-prefix reference |
|---|---:|---:|---:|---:|
| 1 | 37 | 1 | 38 | 38 |
| 2 | 38 | 1 | 39 | 39 |
| 12 | 48 | 1 | 49 | 49 |

**Where did the work go?** The reader's cached path processed 12 new input positions. The writer had already processed 37, giving 49 across the two stages. Ordinary cached decoding in one process also took 49 in Phase 3. A fresh worker without saved state could process 38 positions once and 11 more during decode. Restoring this prefix therefore spared the replacement worker 37 fresh positions compared with that ordinary cached path. The 522 positions belong to the deliberately uncached validation calculation. Comparing 12 with 522 as a speedup would count two different savings together and ignore file I/O and setup.

#### Prove that the reader can decline a bad handoff

The reader ran seven negative checks before generation. It rejected a missing file, a one-token prefix change, a different expected weight digest, an incorrect bundle digest, a missing V tensor, a shortened K tensor and a changed K data type. These are controlled test inputs. The comparisons use local files and a trusted local manifest. They do not authenticate an external sender.

A correct fallback on a cache miss would be to recompute from the input. Here the test records the rejection, then restores the valid bundle. Use the public practice prompt. The report contains token IDs, and the temporary tensors represent prompt-dependent state.

#### What LMCache adds

This helper knows the exact file to open and the exact 37 positions to restore. It has one writer, one reader and no need to choose what to retain. In a serving system, workers must find reusable chunks, decide where to store them, retrieve them into a compatible execution layout and handle misses while serving other users.

The [LMCache quickstart](https://docs.lmcache.ai/getting_started/quickstart.html) describes a standalone cache service and engine connector. Depending on deployment, [LMCache storage backends](https://docs.lmcache.ai/kv_cache/storage_backends/index.html) can extend storage beyond the model worker. Engine-local KV allocation still matters during inference. The external layer gives a worker another place to look for state.

The local result proves that compatible processes can reuse real KV tensors across a process exit. It leaves connector compatibility, accelerator-to-host transfer, network latency, concurrent eviction and any serving speedup open. The next experiment asks whether an actual connector performs that handoff.

Before moving to a dedicated connector, [time restoring saved state against recomputing the prompt](transfer-timing.md). This follow-up keeps one CPU model loaded, changes the prefix length and measures both paths in paired trials.
