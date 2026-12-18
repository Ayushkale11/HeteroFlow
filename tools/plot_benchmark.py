"""Chart the five-run medians from a HeteroFlow benchmark directory."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt


def plot(directory):
    groups = defaultdict(list)
    with (directory / "runs.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            groups[row["workload"], row["operation"], row["mode"]].append(row)

    metrics = [
        ("images_per_second", "Throughput (images/s)", ".0f"),
        ("median_ms", "Median latency (ms)", ".2f"),
        ("p95_ms", "95th percentile (ms)", ".2f"),
    ]
    modes = [("cpu", "CPU"), ("gpu", "GPU"), ("service", "Ignore queues"), ("auto", "Auto")]
    colors = ["#465772", "#8364b5", "#bd7128", "#007f79"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 9), sharey=True)
    fig.subplots_adjust(left=.10, right=.98, top=.77, bottom=.07, wspace=.15, hspace=.45)
    fig.text(.04, .94, "HeteroFlow    /    Scheduling benchmark", fontsize=20, weight="bold")
    fig.text(.04, .89, "24 mixed-size images per run   ·   Median of five runs   ·   "
             "Higher throughput and lower latency are better", fontsize=12)
    for i, (workload, label) in enumerate([("serial", "One at a time"), ("burst", "Burst · up to 8 in flight")]):
        for col, (metric, title, fmt) in enumerate(metrics):
            ax = axes[i, col]
            for offset, (mode, name) in enumerate(modes):
                values = []
                for operation in ("grayscale", "blur", "sobel"):
                    runs = groups[workload, operation, mode]
                    if len(runs) != 5:
                        raise ValueError(f"Incomplete results for {workload} {operation} {mode}")
                    values.append(median(float(r[metric]) for r in runs))
                y = [base - offset * .19 for base in (2, 1, 0)]
                bars = ax.barh(y, values, height=.16, color=colors[offset], label=name)
                ax.bar_label(bars, labels=[format(v, fmt) for v in values], padding=4, fontsize=9)
            ax.set_yticks([1.715, .715, -.285], ["Grayscale", "Blur", "Sobel"])
            ax.set_title(title, loc="left", weight="bold", pad=10)
            ax.set_xlim(0, ax.get_xlim()[1] * 1.18)
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0, pad=6)
            ax.set_axisbelow(True)
            ax.grid(axis="x", color="#e0e6ea")
        axes[i, 0].text(0, 1.17, label, transform=axes[i, 0].transAxes,
                        fontsize=13, weight="bold", color="#00736d")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper right",
               bbox_to_anchor=(.98, .98), frameon=False, ncol=4)
    fig.savefig(directory / "comparison.png", dpi=150)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    plot(parser.parse_args().directory)
