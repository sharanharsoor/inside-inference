# A question worth following

An API gave me a healthy status. A moment later, the same stack returned a bad gateway error. So what had I just proved by checking its health?

That question started **Inside Inference**. I’m Sharan Harsoor. I wanted to understand a language model request well enough to follow it across a process boundary, find the piece of code responsible for a decision and design a small experiment that could prove me wrong.

## Choose a starting point

For the whole story, start with [the first request](chapters/00.md). Each chapter carries a question into the next one. If you already serve a model and have ten minutes, try one of these paths.

- **An answer changed.** Check [routing](chapters/02.md), then examine [the model’s next-token scores](chapters/03.md). A routing choice and a sampling choice happen at different points.
- **Someone is waiting.** Start with [a batch of two](chapters/04.md). Check [how many prompt positions ran again](chapters/05.md) and [which replica had the prefix](chapters/08.md).
- **A new engine looks faster.** Study [the SGLang trace](chapters/06.md), then see [what the speculative decoder actually verified](chapters/07.md).
- **You want to contribute.** Start with [a 502 and a small reproducer](chapters/09.md). Find the narrowest assertion a maintainer could run without your hardware.

## How to read the evidence

The articles explain a particular observation. Open **Run the lab** for the setup, expected behavior and commands. The [experiment index](lab/inference-learning-workbook/EXPERIMENTS.md) follows the observations back to saved files. You can [verify these locally](lab/README.md) without an accelerator. If you download the lab ZIP, extract the two folders side by side. To use the default workbook paths place both in your home directory, or adjust the example variables for your checkout.

The December 2026 experiments include Apple silicon, CPU runs, synthetic services and a local Kubernetes cluster. A fixture can tell us where a request arrived. A real model can tell us how it processed input. A replay lets us test an explanation against the record. These answer different questions. We keep the limits beside the results, especially where a lab can’t reproduce multi-node hardware.

## Help improve a chapter

If a claim stops making sense, share the section link and the smallest example that would settle it. The [contribution guide](https://github.com/sharanharsoor/inside-inference/blob/main/CONTRIBUTING.md) describes how to report a correction or add a measurement. Suggestions from first-time readers are particularly useful. A missing step is often easiest to see on the first pass.
