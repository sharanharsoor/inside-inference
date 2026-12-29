# External KV state on one CPU host

[The handoff](roundtrip.json) records two sequential processes and 12 checked predictions. The original writer had exited before the receiver opened the saved files. Seven incompatible or missing bundle controls were rejected. The temporary tensor data were removed after verification.

[The timing sweep](transfer-benchmark.json) measures a different question. A single loaded model either restored the prefix from a warmed local file and consumed a new suffix or processed the entire sequence. Four lengths, eight paired trials per length and four changed-prefix lookups were checked. Both branches recovered identical greedy IDs at each length. The 128-position example stopped at EOS immediately.

Read the [handoff instructions](../../inference-learning-workbook/assets/phase-05/transfer.md) and [paired trial analysis](../../inference-learning-workbook/assets/phase-05/transfer-timing.md). This host also ran other activity. File-read byte counts and timer boundaries are explicit. No physical device bandwidth, remote connector, GPU or LMCache service was measured.
