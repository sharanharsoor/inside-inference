"""Plot individual cached decode positions from the preserved timing trials."""

import argparse
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    receipt = json.loads(args.input.read_text())
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13, "svg.fonttype": "none"})
    fig, ax = plt.subplots(figsize=(9, 5.3), facecolor="white")
    for prompt, color in ((64, "#2874A6"), (256, "#B76620")):
        rows = [row for row in receipt["trials"] if
                row["prompt_tokens"] == prompt and row["output_tokens"] == 32]
        if len(rows) != 3 or any(len(row["decode_forward_ms"]) != 31 for row in rows):
            raise ValueError("Expected three trials with 31 later decode calls per prompt.")
        columns = [[row["decode_forward_ms"][index] for row in rows] for index in range(31)]
        medians = [statistics.median(column) for column in columns]
        lows = [min(column) for column in columns]
        highs = [max(column) for column in columns]
        positions = list(range(2, 33))
        ax.fill_between(positions, lows, highs, color=color, alpha=0.14, linewidth=0)
        ax.plot(positions, medians, color=color, linewidth=2, marker="o", markersize=3.5,
                label=f"{prompt} input tokens")
    ax.set_xlim(1.5, 32.5)
    ax.set_ylim(0, 20)
    ax.set_xticks([2, 5, 10, 15, 20, 25, 30, 32])
    ax.set_xlabel("Output token being selected; token 1 comes from prefill", labelpad=10)
    ax.set_ylabel("Cached forward time (milliseconds)", labelpad=10)
    ax.grid(axis="y", color="#E3E3E3", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", frameon=False, fontsize=12)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.suptitle("Measured cost of each cached decode pass", x=0.035, y=0.975,
                 ha="left", fontsize=17)
    fig.text(0.035, 0.908, "Lines: median across 3 trials. Shading: observed minimum to maximum.", fontsize=11.5)
    fig.text(0.035, 0.035,
             "Native CPU, float32, 4 threads; all observed trials retained.\n"
             "Processed context grows from 65 to 95 tokens, or from 257 to 287 tokens.", fontsize=11)
    fig.subplots_adjust(left=0.125, right=0.97, top=0.835, bottom=0.235)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "svg"):
        destination = args.output_dir / f"decode-step-timings.{extension}"
        fig.savefig(destination, dpi=180, facecolor="white")
        print(destination)
    plt.close(fig)


if __name__ == "__main__":
    main()
