"""Render a shareable figure from saved CPU timing trials, without model execution."""

import argparse
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

CASES = ((64, 8), (256, 8), (64, 32), (256, 32))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    receipt = json.loads(args.input.read_text())
    groups = [
        [row for row in receipt["trials"] if (
            row["prompt_tokens"], row["output_tokens"]
        ) == case]
        for case in CASES
    ]
    if any(len(group) != 3 for group in groups):
        raise ValueError("This figure describes exactly three trials per case.")
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 13,
        "axes.titlesize": 15,
        "axes.labelsize": 12,
        "svg.fonttype": "none",
    })
    fig, axes = plt.subplots(2, 1, figsize=(9, 8), facecolor="white")
    labels = [f"{prompt} input / {output} output" for prompt, output in CASES]
    panels = (
        ("first_token_ready_ms", "Time until the first token is ready", "#2874A6", 100),
        ("total_local_ms", "Time until all selected tokens are ready", "#B76620", 600),
    )
    for ax, (metric, title, color, upper) in zip(axes, panels):
        values = [[row[metric] for row in group] for group in groups]
        medians = [statistics.median(value) for value in values]
        lows = [median - min(value) for median, value in zip(medians, values)]
        highs = [max(value) - median for median, value in zip(medians, values)]
        ax.barh(range(4), medians, height=0.55, color=color, alpha=0.9, zorder=2)
        ax.errorbar(medians, range(4), xerr=[lows, highs], fmt="none",
                    ecolor="#222222", capsize=4, elinewidth=1.5, zorder=3)
        for index, (median, value) in enumerate(zip(medians, values)):
            ax.text(max(value) + upper * 0.025, index, f"{median:.1f} ms", va="center", fontsize=13)
        ax.set_yticks(range(4), labels)
        ax.invert_yaxis()
        ax.set_xlim(0, upper)
        ax.set_title(title, loc="left", pad=12)
        ax.set_xlabel("Milliseconds")
        ax.grid(axis="x", color="#E3E3E3", linewidth=0.8, zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0, pad=10)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#AAAAAA")
    fig.suptitle("Prompt length and output length affect different waits", x=0.04,
                 y=0.97, ha="left", fontsize=17)
    fig.text(0.04, 0.923, "Native CPU, float32, 4 threads; 3 measured trials per workload", fontsize=12)
    fig.text(0.04, 0.035,
             "Bars show medians; whiskers show observed minimum and maximum.\n"
             "Model loading, tokenization and network time are outside the trial timers.", fontsize=11)
    fig.subplots_adjust(left=0.30, right=0.94, top=0.845, bottom=0.135, hspace=0.65)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "svg"):
        destination = args.output_dir / f"timing-overview.{extension}"
        fig.savefig(destination, dpi=180, facecolor="white")
        print(destination)
    plt.close(fig)


if __name__ == "__main__":
    main()
