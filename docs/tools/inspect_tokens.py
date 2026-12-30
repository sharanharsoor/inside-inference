"""Read the Chapter 3 traces offline. Requires only Python 3.9 or later."""

import argparse
import json
from collections import Counter
from math import isclose
from pathlib import Path
from statistics import mean, median
from textwrap import fill

RESULTS = Path(__file__).resolve().parents[1] / "lab/inference-results/phase03"


def check(ok, reason):
    if not ok:
        raise SystemExit(f"Evidence check failed. {reason}")


def read(name):
    return json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8"))


def same_model(name):
    data = read(name)
    check(
        data["tokenizer_checkpoint_revision"] == read("tokenization")["revision"],
        f"Different tokenizer checkpoint in {name}.",
    )
    return data


def pieces():
    """Inspect token IDs and the conversation the tokenizer rendered."""
    d = read("tokenization")
    question = d["messages"][0]["content"]
    total, raw = len(d["chat_ids"]), d["raw_question_token_count"]
    check(
        total == d["chat_token_count"]
        and 0 < raw <= total
        and question in d["rendered_chat"],
        "Check the chat template and length.",
    )
    print(d["model_id"])
    for e in d["examples"]:
        check(
            len(e["text"]) == e["characters"]
            and len(e["pieces"]) == len(e["ids"]) == e["token_count"],
            "Token example has inconsistent lengths.",
        )
        print(f"{e['text']!r}  {e['token_count']} tokens  {e['ids']}")
    print()
    print(d["rendered_chat"], end="")
    print(f"\nQuestion {raw}   Formatted {total}   Difference {total - raw}")


def first():
    """Look at the last position of the first forward pass."""
    d = same_model("first-forward")
    width = d["vocabulary_size"]
    shape = d["input_ids_shape"]
    check(
        shape == [1, len(read("tokenization")["chat_ids"])]
        and d["logits_shape"] == shape + [width]
        and d["last_position_logits_shape"] == [width]
        and d["forward_calls"] == 1
        and not d["use_cache"],
        "Unexpected first forward pass.",
    )
    top = d["top_next_tokens"]
    mass = [r["probability"] for r in top]
    check(
        mass == sorted(mass, reverse=True)
        and min(mass) >= 0
        and sum(mass) <= 1
        and top[0] == d["greedy_next_token"],
        "Check first-token ranking.",
    )
    print(
        f"Input {shape}   Logits {d['logits_shape']}   Last {d['last_position_logits_shape']}"
    )
    print("   ID  Token   Probability")
    for r in top:
        print(f"{r['id']:5}  {r['text']!r:8}  {r['probability']:9.2%}")
    print(f"Greedy choice {top[0]['text']!r} (ID {top[0]['id']})")


def steps():
    """Compare two decoding paths against a separate full-prefix run."""
    d, baseline = same_model("kv-decode-comparison"), same_model("greedy-decode")
    start = read("tokenization")["chat_token_count"]
    rows, ids = d["steps"], d["generated_token_ids"]
    check(
        len(rows) == len(ids) == d["forward_calls_per_path"]
        and ids == baseline["generated_token_ids"][: len(rows)]
        and not baseline["use_cache"]
        and ids[0] == same_model("first-forward")["greedy_next_token"]["id"]
        and d["all_step_logits_close"]
        and d["all_step_greedy_tokens_match"],
        "The greedy runs or comparison flags disagree.",
    )
    old = full_sum = 0
    print("Step  Full  Old KV  Fresh  KV after     ID  Chosen")
    for i, r in enumerate(rows):
        full, fresh = r["uncached_input_tokens"], r["cached_fresh_input_tokens"]
        after, text = r["kv_tokens_after_forward"], r["selected_token_text"]
        check(
            r["step"] == i + 1
            and full == start + i == old + fresh == after
            and r["first_layer_K_shape"] == r["first_layer_V_shape"]
            and r["first_layer_K_shape"][2] == after
            and r["selected_token_id"] == ids[i]
            and text == baseline["steps"][i]["selected_token_text"]
            and full == baseline["steps"][i]["input_tokens"]
            and ids[i] == baseline["steps"][i]["selected_token_id"],
            f"Length or choice mismatch at step {i + 1}.",
        )
        print(
            f"{i + 1:4}  {full:4}  {old:6}  {fresh:5}  {after:8}  {ids[i]:5}  {text!r}"
        )
        old, full_sum = after, full_sum + full
    check(
        full_sum == d["uncached_input_positions_total"]
        and old == d["final_cache_tokens"] == d["cached_fresh_input_positions_total"]
        and start + len(ids) == d["final_prompt_plus_output_tokens"]
        and d["generated_text"] == "".join(r["selected_token_text"] for r in rows),
        "Incorrect totals or output.",
    )
    print(
        f"\nFull inputs {full_sum}   Fresh inputs {old}   Prompt + output {start + len(ids)}"
    )
    print(
        f"All {len(rows)} choices match. Largest absolute logit gap "
        f"{max(r['max_abs_logit_difference'] for r in rows):.3g}"
    )
    print(d["generated_text"])


def heads():
    """Check the dimensions before projection, in attention and in the cache."""
    d = same_model("qkv-inspection")
    q, kv, width = d["query_heads"], d["kv_heads"], d["head_dimension"]
    per_group = d["query_heads_per_kv_head"]
    check(
        q == kv * per_group
        and q * width == d["hidden_size"]
        and d["prompt_selected_token"]
        == same_model("first-forward")["greedy_next_token"]["text"],
        "Check head grouping and hidden width.",
    )
    print(
        f"Layer {d['inspected_layer_index']}   {q} query heads   {kv} KV heads   "
        f"{width} values per head"
    )
    print(f"{per_group} queries per shared key and value at each position\n")
    columns = []
    for name, row in zip(
        ("prefill", "cached_decode"), same_model("kv-decode-comparison")["steps"]
    ):
        phase = d[name]
        n, length = phase["fresh_input_tokens"], phase["cached_token_positions"]
        proj = phase["projections_before_head_reshape_and_RoPE"]
        col = {"Layer input": proj["q_proj"]["input_shape"]}
        for letter, count in (("q", q), ("k", kv), ("v", kv)):
            t = proj[f"{letter}_proj"]
            check(
                t["input_shape"] == [1, n, d["hidden_size"]]
                and t["output_shape"] == [1, n, count * width],
                "Projection shape mismatch.",
            )
            col[f"{letter.upper()} projection"] = t["output_shape"]
        col["Attention"] = phase["first_layer_attention_weights_shape"]
        col["Cached K"] = phase["first_layer_cached_K_shape"]
        col["Cached V"] = phase["first_layer_cached_V_shape"]
        check(
            col["Attention"] == [1, q, n, length]
            and col["Cached K"] == col["Cached V"] == [1, kv, length, width]
            and col["Cached K"] == row["first_layer_K_shape"]
            and row["cached_fresh_input_tokens"] == n,
            "Cache or attention shape mismatch.",
        )
        columns.append(col)
    a, b = columns
    print(f"{'':14}{'Prefill':18}After feeding {d['prompt_selected_token']!r}")
    for key in a:
        print(f"{key:14}{a[key]!s:18}{b[key]}")


def timing():
    """Recompute medians across trials, using one mean per trial for decode."""
    d = read("prefill-decode-timing")
    fields = (
        "prefill_forward_ms",
        "first_token_ready_ms",
        "mean_decode_forward_ms",
        "total_local_ms",
    )
    grouped = {}
    for row in d["trials"]:
        p, n = row["prompt_tokens"], row["output_tokens"]
        ready, decode = row["ready_times_ms"], row["decode_forward_ms"]
        check(
            len(ready) == n == len(decode) + 1
            and sorted(ready) == ready
            and 0 < row["prefill_forward_ms"] <= ready[0]
            and row["final_cache_tokens"] == p + n - 1
            and ready[0] == row["first_token_ready_ms"]
            and isclose(mean(decode), row["mean_decode_forward_ms"])
            and ready[-1] <= row["total_local_ms"],
            "Timing trial mismatch.",
        )
        grouped.setdefault((p, n), []).append(row)
    print(
        f"{d['device'].upper()}   {d['threads']} threads   {d['repetitions']} timed trials per row"
    )
    print("Medians in ms. Decode is the mean per forward within a trial.")
    print("Input  Output  Prefill  First ready  Decode   Total")
    for s in d["summaries"]:
        p, n = s["prompt_tokens"], s["output_tokens"]
        trials = grouped.pop((p, n), [])
        check(
            len(trials) == d["repetitions"] == len({t["repetition"] for t in trials}),
            "Unexpected number of trials.",
        )
        values = [median(t[field] for t in trials) for field in fields]
        check(
            all(isclose(s[field]["median"], v) for field, v in zip(fields, values)),
            "Timing summary disagrees with raw trials.",
        )
        print(
            f"{p:5}  {n:6}  {values[0]:7.2f}  {values[1]:11.2f}  {values[2]:6.2f}  {values[3]:6.2f}"
        )
    check(not grouped, "Timing summary omitted a workload.")


def edges():
    """Compare the first and last five decode forwards across three repeats."""
    d = read("prefill-decode-timing")
    print("32 choices per reply. Median of 15 calls per column, in ms.")
    print("Prompt   Calls 1-5   Calls 27-31")
    for length in (64, 256):
        trials = [
            r for r in d["trials"]
            if r["prompt_tokens"] == length and r["output_tokens"] == 32
        ]
        series = [t["decode_forward_ms"] for t in trials]
        check(
            len({r["repetition"] for r in trials}) == len(trials) == 3
            and all(len(times) == 31 and min(times) > 0 for times in series),
            f"Expected three complete runs for {length} prompt tokens.",
        )
        first = median(ms for times in series for ms in times[:5])
        last = median(ms for times in series for ms in times[-5:])
        print(f"{length:6} {first:11.2f} {last:13.2f}")


def sampling():
    """Contrast repeated draws at a fixed position with sampled continuations."""
    d, runs = same_model("sampling-inspection"), same_model("sampled-generations")
    top = same_model("first-forward")["greedy_next_token"]
    check(
        d["greedy_token"]["id"] == top["id"]
        and d["forward_calls"] == 1
        and len(runs["prompt_token_ids"]) == d["input_tokens"]
        and runs["prompt_token_ids"] == read("tokenization")["chat_ids"]
        and runs["fresh_cache_per_generation"]
        and runs["use_cache"]
        and not (
            d["additional_top_k_or_top_p_filter"]
            or runs["additional_top_k_or_top_p_filter"]
        ),
        "Check sampling controls.",
    )
    draws, token = d["independent_draws_per_temperature"], top["text"]
    print(
        f"First token only, reset seed {d['seed_reset_per_temperature']} per temperature"
    )
    print(f"Temp   P({token})     {token} draws  Distinct IDs")
    for r in d["temperature_results"]:
        leader = r["top_five_probabilities"][0]
        counts = Counter(r["sampled_token_ids"])
        check(
            leader["id"] == top["id"] == r["greedy_id_after_scaling"]
            and (
                r["temperature"] != 1
                or isclose(leader["probability"], top["probability"])
            )
            and sum(counts.values()) == draws
            and counts == {x["id"]: x["count"] for x in r["sampled_counts"]},
            "Sampling counts or leader mismatch.",
        )
        print(
            f"{r['temperature']:4.1f}   {leader['probability']:6.2%}   "
            f"{counts[top['id']]:2}/{draws}      {len(counts):2}"
        )
    pair = [
        r for r in runs["results"] if r["mode"] == "sampling" and r["temperature"] == 1
    ]
    check(
        len(pair) == 2 and pair[0]["seed"] != pair[1]["seed"],
        "Expected two seeds at T=1.",
    )
    for r in pair:
        check(
            len(r["steps"]) == r["selected_output_tokens"]
            and [v["selected_token_id"] for v in r["steps"]] == r["generated_token_ids"]
            and "".join(v["selected_token_text"] for v in r["steps"])
            == r["generated_text"],
            "Continuation differs from its saved steps.",
        )
    diff = next(
        (
            i
            for i, (a, b) in enumerate(zip(*(r["generated_token_ids"] for r in pair)))
            if a != b
        ),
        None,
    )
    check(diff is not None, "No divergence found.")
    shared = "".join(x["selected_token_text"] for x in pair[0]["steps"][:diff])
    print(f"\nT = 1.0, shared output {shared!r}")
    for r in pair:
        step = r["steps"][diff]
        print(
            f"Seed {r['seed']}   Choice {diff + 1}   ID {step['selected_token_id']}   "
            f"{step['selected_token_text']!r}"
        )
        print(fill(r["generated_text"], width=64))


COMMANDS = (pieces, first, steps, heads, timing, edges, sampling)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = {f.__name__: f for f in COMMANDS}
    parser.add_argument("view", choices=actions)
    args = parser.parse_args()
    try:
        actions[args.view]()
    except (OSError, KeyError, IndexError, ValueError, TypeError) as error:
        parser.error(f"Could not read the saved evidence. {error}")
