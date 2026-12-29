# Inside inference | Laboratory archive

[Start with the experiment index](inference-learning-workbook/EXPERIMENTS.md) or [follow the first request](inference-learning-workbook/phase-00-machine-and-request.md). Keep the workbook and measurements side by side. An ordinary Markdown reader can open each chapter. For diagrams in code blocks choose a reader that supports Mermaid. You can inspect the measurements without a cloud account or a running engine.

## Verify the saved results

Open a terminal in this folder. The first command reads saved data and checks the file manifest. It requires Python 3.10 or newer. The second rebuilds several measurements from log excerpts and runs two offline test suites using temporary copies. The third checks chapter links and parses shell examples with zsh. These checks do not download models or start services.

~~~bash
python3 -B inference-learning-workbook/check_results.py
python3 -B inference-learning-workbook/rebuild_traces.py
python3 -B inference-learning-workbook/validate_workbook.py
~~~

The manifest covers this public edition. Its five standalone diagrams and editable sources are adapted for offline use, and the SGLang installation reference has moved. The recorded measurements are unchanged. Editing your copy changes its checksums. Keep a clean copy for comparison. Offline checks verify evidence consistency. To make a new measurement use the chapter's live commands and a fresh lab directory.

## What is here

- Ten chapters covering the Mac lab, Semantic Router, model inference, vLLM, cache state, SGLang, speculative decoding, replica scheduling and the capstone.
- Worked investigations, source links, scripts, configuration files, diagrams with editable sources and the saved experimental traces. See the [diagram gallery](inference-learning-workbook/assets/visuals/index.html), [radix exercise](inference-learning-workbook/assets/phase-06/radix-lab.html) and [speculative decoding replay](inference-learning-workbook/assets/phase-07/replay.html). The 512-position waterfall and its static companion use the recorded measurements and work offline.
- The evidence directory contains selected records. Some are reduced to the fields needed for the analysis. User directories in examples have been generalized. The original working folders, credentials, model weights, container images and package installations are excluded.
- All readings concern the tested versions. Timing results are machine-specific. The [limits section](inference-learning-workbook/EXPERIMENTS.md#evidence-boundaries) lists which extensions still need hardware or integration work.

Some replay examples assume the workbook sits at $HOME/inference-learning-workbook. Set the workbook paths in those examples to the actual extracted folder. Read the prerequisites and cleanup instructions before running a live experiment. Only the hosted examples require a provider account and may incur an API charge. The local controls work independently.
