# Running the examples

Open a terminal in the unpacked `inside-inference` folder. A checkout of the repository works from the same directory. The [published book](https://sharanharsoor.github.io/inside-inference/) and the Markdown in `chapters` give the steps in reading order.

Try a saved result with Python 3.9 or later. These commands use the standard library and local files.

```bash
python3 -B tools/first_requests.py outage
python3 -B tools/first_requests.py memory
python3 -B tools/first_requests.py staging
python3 -B tools/inspect_routing.py invoices
python3 -B tools/inspect_routing.py similarity
python3 -B tools/inspect_tokens.py steps
python3 -B tools/inspect_tokens.py edges
python3 -B tools/attention_probe.py read examples/tokens/attention.json
python3 -B tools/prefix_probe.py read examples/tokens/invoices.json
python3 -B tools/inspect_engine.py batching
python3 -B tools/inspect_engine.py waits
python3 -B tools/slot_probe.py read examples/engine
python3 -B tools/inspect_engine.py chunks
python3 -B tools/inspect_engine.py cancel
python3 -B tools/prompt_positions.py read examples/engine/positions.json
python3 -B tools/inspect_kv.py geometry
python3 -B tools/inspect_kv.py toy
python3 -B tools/inspect_kv.py shelf
python3 -B tools/kv_boundary.py read examples/kv/boundaries.json
python3 -B tools/inspect_kv.py prefix
python3 -B tools/kv_inventory.py read examples/kv/replication.json
python3 -B tools/inspect_kv.py pressure
python3 -B tools/inspect_kv.py preempt
python3 -B tools/kv_pauses.py read examples/kv/pauses.json
python3 -B tools/inspect_kv.py transfer
python3 -B tools/inspect_kv.py handoff
python3 -B tools/inspect_kv.py cost
python3 -B tools/inspect_kv.py repeat
python3 -B tools/inspect_sglang.py radix
python3 -B tools/inspect_sglang.py requests
python3 -B tools/inspect_sglang.py pressure
python3 -B tools/inspect_sglang.py capacity
python3 -B tools/sglang_cuts.py read examples/sglang/cuts.json
python3 -B tools/sglang_cuts.py fork examples/sglang/cuts.json
python3 -B tools/inspect_sglang.py prefix
python3 -B tools/inspect_sglang.py attention
python3 -B tools/inspect_sglang.py comparison
python3 -B tools/inspect_sglang.py streams
python3 -B tools/inspect_sglang.py batches
python3 -B tools/inspect_sglang.py schema
python3 -B tools/inspect_draft.py all
python3 -B tools/draft_repair.py read
python3 -B tools/draft_horizon.py
python3 -B tools/inspect_distributed.py all
python3 -B tools/inspect_capstone.py all
```

For a smaller check, try `python3 -B tools/inspect_draft.py experts`, `python3 -B tools/inspect_distributed.py evidence` or `python3 -B tools/inspect_capstone.py usage`. Chapter 9 also has `endings`, `totals` and `contract`. Those read the saved rows and make changes only to copies in memory.

To exercise the real Python event decoder with synthetic data, use the [isolated five-cut experiment](chapters/09.md#cut-the-stream-yourself). No API key is needed. The [source](tools/stream_endings.py) also supports `--record` to print fresh JSON without overwriting the book's record.

To compile the two historical Go probes, follow [the receipt experiment](chapters/09.md#run-the-two-receipt-experiments) after preparing the checkout in that chapter. The [replay driver](tools/replay_usage.py) uses the local Git objects and Go toolchain in a temporary directory. The readings check the saved examples. Only the Go run executes the pinned upstream code.

## Find the matching files

* **View code** in a web chapter opens the exact example. **Source** beside an output goes to its command or explanation. Follow the file links below the command to inspect the full program. Each page offers a single-file download. For programs with imports or data dependencies, keep this whole directory together.
* `commands/00` through `commands/09` in this download contain the individual snippets in chapter order. The two digits in a filename count all examples, including results and flow diagrams. Gaps are intentional. A letter marks a later insertion. For example, `22a` follows `22` without changing the link to `23`. In a Git checkout the snippets are in `docs/commands`.
* Some files illustrate a fragment of a program or a request payload. Read the accompanying instructions before running commands. Many share shell variables. Start from the chapter setup, and copy commands into the same terminal in order. Do not execute the folder as a script.
* `tools` and `lab/inference-learning-workbook/assets` contain complete programs. `examples` and `lab/inference-results` contain saved data. `lab/SHA256SUMS` covers the original lab archive. The later book experiments live outside that archive.
* `lab/inference-learning-workbook` contains detailed worksheets. Check each lab's dependencies, platform and service requirements. Live runs may start processes, download weights or call a paid provider. This archive includes no service credentials, model weights or Python environments.
* For the original figures, see `art` and the Python drawing programs in `tools`. The [contribution guide](CONTRIBUTING.md) describes how to rebuild the reader.
