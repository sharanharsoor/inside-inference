# Which confidence did you mean?

“Send the request straight through if the model is at least 95% confident.” Two engineers could implement that instruction against the same nine saved decisions. One would accept eight requests. The other would accept six.

## A Python question with two good answers

A student asks for a Python function that computes the derivative of x squared. You have a programming tutor and a math tutor. Which should get the question?

We sent that sentence through a live gateway using [Vela Domain](https://huggingface.co/vllm-sr/Vela-1.0-Encoder-307M-Domain), a classifier trained to recognize 14 subjects. The [gateway policy](../lab/inference-learning-workbook/assets/phase-02/two-real.yaml) chose computer science and sent the request to Qwen. In a separate experiment we gave the same sentence to D3.1 Nano and asked it to choose the primary subject from three descriptions. It chose math.

The difference is quite reasonable. A programming teacher can ask whether the function works for negative numbers. A calculus teacher can ask whether the student knows why the derivative is 2x. We had deliberately left that prompt ungraded. What surprised us was how decisively the three-way model seemed to favor math, until we read one field farther down.

Here are the [recorded D3.1 Nano results](../lab/inference-results/phase02/d3.json) for three requests, rounded for display.

| Request | Winning choice | Winning probability | Confidence |
|---|---|---:|---:|
| Differentiate x squared | Math | 0.9980 | 0.9854 |
| Write the derivative function | Math | 0.9621 | 0.8444 |
| Explain recursion through factorial | Computer science | 0.7853 | 0.5027 |

Why does the second row put 96% of its probability on math while reporting confidence below 85%?

## Two numbers from one distribution

A **decision model** takes a situation and a question with a defined answer format. We gave D3.1 Nano the student's words as the situation, called `state` in its interface. The question included a short explanation of what counts as computer science, math or other. The [experiment code](../lab/inference-learning-workbook/assets/phase-02/decision-model/paired.py) calls `system_one` and saves the resulting distribution, a probability for each option. The program never asks D3 to write the function.

The winning probability is the largest of those three numbers. To understand the other field, look for `_confidence` in the [published D3.1 runtime](https://huggingface.co/vllm-sr/d3.1-nano/blob/main/d3_runtime.py). For these choices it uses **Shannon entropy**, a measure of how spread out the probabilities are. A three-way tie has the greatest possible entropy, log(3). Put all the weight on one choice and entropy falls to zero. Divide by that maximum, then subtract from one, and you get a measure of concentration.

You can check the arithmetic without installing a model. From the lab directory, run this against the archived records.

```python
import json
from math import isclose, log
from pathlib import Path

rows = json.loads(Path("inference-results/phase02/d3.json").read_text())["rows"]
by_top = by_confidence = 0
for row in rows:
    answer = row["response"]
    p = list(answer["probabilities"].values())
    entropy = -sum(x * log(x) for x in p if x > 0)
    confidence = 1 - entropy / log(len(p))
    assert isclose(confidence, answer["confidence"], abs_tol=1e-12)
    by_top += max(p) >= 0.95
    by_confidence += confidence >= 0.95
print(by_top, by_confidence)
```

All nine values matched within rounding error. The output was `8 6`. The imagined rules disagree on the derivative function and on an addition problem that mentions Python. We applied those cutoffs after the fact. Neither controlled the live gateway.

Even a very concentrated prediction can be wrong. **Calibration** asks whether expressed probabilities match observed frequencies over many comparable cases. If we collect predictions near 0.9, do roughly nine out of ten come true? [Guo and colleagues](https://proceedings.mlr.press/v70/guo17a.html) explain why a classifier's accuracy and calibration deserve separate checks. Here we would also have to specify the event. Agreement with a subject label and a student's success with the answer are two different events.

## How much work hides behind one call?

Try splitting the derivative problem into two yes-or-no questions. Does the user want executable code? Does answering require calculus? Both can be true. The application could ask a programming tutor to implement the function and check its behavior against an independently computed result. That's a proposed policy. Our original three-way question couldn't express both needs at once.

The [D3.1 Nano model card](https://huggingface.co/vllm-sr/d3.1-nano) describes choices, binary judgments and ratings on a supplied scale. Several questions can travel in one call. The card describes a separate forward pass over the input for each question. A forward pass is one evaluation of the model's learned computations. Grouping requests at the interface tells us little about how much work is shared inside.

[MOBIUS-1](https://huggingface.co/vllm-sr/mobius-1#how-it-works) takes a different approach. Its core reads the input in both directions. Each question can attend to that shared input and its own words, while the other questions remain hidden from it. A dedicated output position for each question supplies its answer. Extensions such as field extraction and checking an answer against a source use a second pass.

```mermaid
flowchart TD
    S[Shared input representation] --> A[Does the user need code?]
    S --> B[Does the answer involve calculus?]
    A --> C[Code decision]
    B --> D[Math decision]
    C --> P[Application policy]
    D --> P
```

Imagine asking twenty questions about one long document. The ability to share the document computation could matter a great deal. Now imagine a single binary question about a short chat. There's much less repeated work available to share. I'd time both workloads, then vary the number of questions at a fixed document length. We ran the D3.1 Nano subject experiment on a CPU. We didn't run MOBIUS or measure this comparison.

## Three ways to read a benchmark

A search for “JevBench” can lead to quite different experiments. Before copying a number, find the score definition and the edition that produced it.

**JevBench by Benchmark Heaven** evaluates typed decisions, including their accuracy, calibration, speed and cost. In [the archived v1.6.1 release](https://benchmarkheaven.com/jev-models/v1.6.1), the open-weights ranking used the average of its Intelligence and Calibration scores, subject to cost and latency limits. A separate composite incorporated speed and cost directly. A faster implementation could change eligibility even if every answer stayed identical.

**The [JevBench coherence tests](https://jevbench.github.io/)** ask what happens when you transform a question while leaving its subject matter alone. If the probabilities for a statement and its exact negation add to 1.4, something has gone wrong. You can spot that inconsistency without knowing the true answer. A model can also be consistently wrong.

**The [Jev Decision Index](https://github.com/apolinario/decision-index)** is the benchmark named on the D3.1 and MOBIUS cards. Its public suite combines 37 benchmarks across five areas, adjusts for chance and accounts for unanswered requests. An index of 63 does not mean 63 correct answers out of 100. In text edition 0.4 the Full score uses private tests entirely, with 60% for related skills and 40% for new domains. The public run still has to be submitted.

The small print changes the comparison again. The [D3.1 Nano evaluation](https://huggingface.co/vllm-sr/d3.1-nano#evaluation) reports 62.96 on the public 0.3 text suite. Its benchmark engine evaluates choice options in both orders and averages corresponding probabilities. The ordinary model interface used in our experiment reads one order. [MOBIUS-1's results](https://huggingface.co/vllm-sr/mobius-1#results) report 74.02 on a held-back half of that public suite. These are publisher measurements with different evaluation procedures. Subtracting the numbers would tell us little about the benefit of switching our tutor.

## Give the student a vote

I'd start the next experiment with a fixed set of student questions and get an answer from **both** tutors for each. Hide their names. Check the code with tests and grade the explanation with a rubric agreed before reading it. Allow both answers to pass or both to fail. If we only inspect the chosen tutor's work, the cost of choosing the other one stays invisible.

Then replay each proposed routing policy against those paired results. Include the simplest alternatives, always using one tutor or always using the other. Count successful answers, the share sent for review, errors among automatically accepted requests, and the time and cost of making each decision. Keep a fresh set of questions aside until the thresholds are fixed.

For our original student, even that careful experiment needs one more detail. When they close the chat, do they need to run a working function or explain why it works?
