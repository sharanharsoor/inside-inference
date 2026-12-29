# Inside Inference

**[Read the book](https://sharanharsoor.github.io/inside-inference/)** · [Visual index](https://sharanharsoor.github.io/inside-inference/notes/atlas.html) · [Labs](https://sharanharsoor.github.io/inside-inference/laboratory.html) · [Download all code and data](https://sharanharsoor.github.io/inside-inference/inside-inference-code.zip) · [Run the examples](CODE.md)

A model server reports healthy. A chat request fails. The next request works, and repeating it makes the first word arrive much sooner. **What happened between the terminal and the first word?**

Inside Inference follows that question through a gateway, a model, a busy inference engine and a pool of replicas. You can read from the beginning or come in through a trace you recognize. Each chapter links to the experiment behind it. The saved measurements let you check the argument without buying GPU time.

![How a request travels through the gateway and uses the response store](lab/inference-learning-workbook/assets/images/architecture-with-storage.svg)

## Chapters

| | Read the Markdown | What to watch for |
|---|---|---|
| 00 | [Who answered on localhost?](chapters/00.md) | What a successful health check can establish |
| 01 | [Who remembered the order number?](chapters/01.md) | Envoy, Semantic Router and a reply stored in Redis |
| 02 | [The invoice that changed its total](chapters/02.md) | Where a classifier's score becomes a routing decision |
| 03 | [The missing fiftieth token](chapters/03.md) | Tokenization, attention, prefill, sampling and decode |
| 04 | [The moment vLLM lets someone else in](chapters/04.md) | A scheduler admitting a second request into a running batch |
| 05 | [What survives when a reader leaves?](chapters/05.md) | KV blocks, prefix reuse, preemption and moving state |
| 06 | [The branch SGLang lets go](chapters/06.md) | Radix trees, shared prefixes and eviction |
| 07 | [When guessing costs more than thinking](chapters/07.md) | Draft tokens, verification and the price of rejection |
| 08 | [The replica that forgot the prompt](chapters/08.md) | The llm-d picker, cache locality and scaling |
| 09 | [The answer that never came back](chapters/09.md) | A failure across service boundaries and a reproducible case for maintainers |

## Read across chapters

- **Follow a request.** [Port ownership](notes/ports.md), [a decision model's confidence](notes/decisions.md) and [two different 502 responses](notes/pools.md).
- **Read the math and code.** [Grouped-query attention by hand](notes/heads.md), [kernel fallbacks](notes/kernels.md) and [the path from `llm.chat()` to a worker](notes/engine.md).
- **Evaluate a performance claim.** [One benchmark, three winners](notes/benchmarks.md), [what changed when the cache shrank](notes/tenfold.md) and [the cost of moving a prompt](notes/disaggregation.md).
- **Explore the figures and sources.** [A visual index of one request](notes/atlas.md) and [papers, engineering articles and source references](notes/reading.md).

## Put a measurement to the test

The [lab archive](lab/README.md) contains the workbook, scripts, diagrams, sample configurations and recorded results. Start with the [experiment index](lab/inference-learning-workbook/EXPERIMENTS.md). It separates original runs, replays, simulations and extensions that require other hardware. A laptop CPU, a Metal GPU and a synthetic backend answer different questions. Keep the conditions attached to each number.

Run these commands from the repository root with Python 3.10 or newer. The last check uses zsh. These checks work offline.

```sh
python3 -B lab/inference-learning-workbook/check_results.py
python3 -B lab/inference-learning-workbook/rebuild_traces.py
python3 -B lab/inference-learning-workbook/validate_workbook.py
```

## Read offline or contribute

For a copy that works without a connection, [download the entire book](https://github.com/sharanharsoor/inside-inference/archive/refs/heads/main.zip), extract it and open [docs/index.html](docs/index.html) in a browser. The articles, diagrams, search and local source pages travel with it. External papers, model downloads and upstream repositories still need a connection. To preview the GitHub Pages edition locally, run the following command from the repository root and open [localhost](http://127.0.0.1:8000/).

```sh
python3 -m http.server 8000 --bind 127.0.0.1 --directory docs
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for build instructions and ways to report a confusing passage, correct a trace or contribute an experiment. The typefaces ship with their licenses in [docs/theme/fonts](docs/theme/fonts).
