import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm


RESULTS = Path("runs/gradmem")
SERIES = (
    ("pytorch", "Оригинал", "#384963", "o"),
    ("cublas_triton", "cuBLAS + Triton", "#C25316", "s"),
    ("builtin_gelu", "F.gelu(tanh)", "#007869", "D"),
)
COLORS = LinearSegmentedColormap.from_list(
    "speedup", [(0, "#F6B989"), (0.5, "#F2F6FB"), (0.75, "#93D8C8"), (1, "#056451")]
)


def plot_times(ax, cases, batches, lengths, metric, series):
    for i, batch in enumerate(batches):
        start = i * (len(lengths) + 1)
        xs = np.arange(len(lengths)) + start
        for name, label, color, marker in series:
            ms = [float(cases[batch, s][f"{name}_{metric}_p50_ms"]) for s in lengths]
            ax.plot(xs, ms, marker=marker, label=label if i == 0 else None, color=color, lw=1.8,
                    ms=7 if name == "cublas_triton" else 4, mfc="white" if name == "cublas_triton" else color)
        ax.text(xs.mean(), 0.96, f"B = {batch}", ha="center", va="top",
                transform=ax.get_xaxis_transform(), color="#435268", weight="bold")
        if i:
            ax.axvline(start - 1, color="#D4DDE4", lw=1)
    ticks = [i * (len(lengths) + 1) + j for i in range(len(batches)) for j in range(len(lengths))]
    ax.set_xticks(ticks, lengths * len(batches), fontsize=9)
    ax.set_yscale("log", base=2)
    ax.set_ylim((10, 560) if metric == "inner" else (42, 1050))
    ax.yaxis.set_major_formatter("{x:.0f}")
    ax.grid(axis="y", color="#E0E7EE")
    ax.set_axisbelow(True)
    ax.set_xlim(-0.75, ticks[-1] + 0.75)


def plot_speedups(ax, cases, batches, lengths, metric, name):
    key = f"{name}_{metric}_speedup"
    ratios = np.array([[float(cases[b, s][key]) for s in lengths] for b in batches])
    norm = TwoSlopeNorm(1, vmin=min(0.8, ratios.min()), vmax=max(1.27, ratios.max()))
    ax.imshow(ratios, cmap=COLORS, norm=norm, aspect="auto")
    for (i, j), ratio in np.ndenumerate(ratios):
        ax.text(j, i, f"{ratio:.2f}×".replace(".", ","), ha="center", va="center",
                color="white" if ratio > 1.21 else "#142535", weight="bold", fontsize=11)
    ax.set_xticks(range(len(lengths)), lengths)
    ax.set_yticks(range(len(batches)), [f"B = {b}" for b in batches])
    ax.set_xticks(np.arange(len(lengths) - 1) + 0.5, minor=True)
    ax.set_yticks(np.arange(len(batches) - 1) + 0.5, minor=True)
    ax.grid(which="minor", color="white", lw=3)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=RESULTS)
    results = parser.parse_args().results
    config = json.loads((results / "metadata.json").read_text())
    with (results / "summary.csv").open() as file:
        cases = {(int(r["batch"]), int(r["context"])): r for r in csv.DictReader(file)}
    batches, lengths = config["batches"], config["contexts"]
    series = list(SERIES)
    if backend := config.get("compile_backend"):
        series.append(("compiled", f"torch.compile · {backend}", "#BB3270", "x"))
    widths = [1.95] + [1] * (len(series) - 1)
    fig, axes = plt.subplots(2, len(series), figsize=(4 * sum(widths), 8.6), width_ratios=widths)
    fig.subplots_adjust(left=0.052, right=0.975, top=0.77, bottom=0.13, hspace=0.44, wspace=0.26)
    fig.text(0.042, 0.927, "GradMem   /   Время работы и ускорение относительно оригинала",
             fontsize=21, weight="bold", color="#152637")
    fig.text(0.042, 0.876, f"{config['gpu']}   ·   GPT-2   ·   FP32   ·   {config['warmup']} прогревов"
             f"   ·   {config['repeats']} замеров на вариант   ·   один шаг WRITE и один READ", fontsize=12,
             color="#435268")
    for (left, *others), metric, title in zip(axes, ("inner", "inference"), ("Inner backward", "Инференс")):
        plot_times(left, cases, batches, lengths, metric, series)
        left.set_title(f"{title} · медиана, мс · логарифмическая шкала", loc="left", weight="bold", pad=13)
        for ax, (name, label, color, _) in zip(others, series[1:]):
            plot_speedups(ax, cases, batches, lengths, metric, name)
            ax.set_title(label, color=color, weight="bold", pad=13)
    for ax in axes.flat:
        ax.spines[:].set_visible(False)
        ax.tick_params(which="both", length=0, pad=6)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower left", bbox_to_anchor=(0.04, 0.012),
               frameon=False, ncol=len(series), fontsize=10)
    fig.text(0.51, 0.036, "B — батч. По горизонтали — длина текста без 8 токенов памяти. Выше 1× — быстрее.",
             fontsize=10.5, color="#435268")
    fig.savefig(results / "benchmark.png", dpi=180)


if __name__ == "__main__":
    main()
