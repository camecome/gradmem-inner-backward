import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.ticker import FuncFormatter


RESULTS = Path("runs/operation")
SERIES = (
    ("triton", "Triton · фиксированный блок", "#C45219", "^-"),
    ("pytorch", "PyTorch · gelu_new", "#3862AB", "o-"),
    ("builtin_gelu", "PyTorch · F.gelu(tanh)", "#8553A4", "s--"),
    ("cublas_triton", "cuBLAS + Triton", "#01816C", "o-"),
    ("autotuned", "Triton · autotuning", "#22283E", "D-"),
)


def plot_speedup(ax, rows: list[dict], target: str, baseline: str, label: str) -> None:
    batches = sorted({int(row["batch"]) for row in rows})
    lengths = sorted({int(row["context"]) for row in rows})
    speedup = {
        (int(r["batch"]), int(r["context"])): float(r[f"{target}_vs_{baseline}"])
        for r in rows
    }
    values = np.array([[speedup[b, s] for s in lengths] for b in batches])
    ax.set_title(f"Ускорение относительно {label}", loc="left", weight="bold", pad=9)
    colors = LinearSegmentedColormap.from_list("speedup", ["#FAC69D", "#F2F5F7", "#53C1A9"])
    norm = TwoSlopeNorm(vmin=0, vcenter=1, vmax=max(2, np.ceil(values.max())))
    ax.imshow(values, cmap=colors, norm=norm, aspect="auto")
    for (i, j), value in np.ndenumerate(values):
        ax.text(j, i, f"{value:.2f}×".replace(".", ","), ha="center", va="center",
                color="#192739", size=12, weight="bold")
    ax.set_xticks(range(len(lengths)), [f"S = {s}" for s in lengths])
    ax.set_yticks(range(len(batches)), [f"B = {b}" for b in batches])
    ax.set_xticks(np.arange(len(lengths) - 1) + 0.5, minor=True)
    ax.set_yticks(np.arange(len(batches) - 1) + 0.5, minor=True)
    ax.grid(which="minor", color="white", linewidth=3)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--separate", action="store_true", help="Plot the separate series")
    parser.add_argument("--results", type=Path, default=RESULTS)
    args = parser.parse_args()
    results = args.results / "separate" if args.separate else args.results
    config = json.loads((results / "metadata.json").read_text())
    with (results / "summary.csv").open() as file:
        rows = sorted(csv.DictReader(file), key=lambda row: int(row["rows"]))

    series = list(SERIES)
    if backend := config.get("compile_backend"):
        series.append(("compiled", f"torch.compile · {backend}", "#BB3270", "x--"))
    target, title = series[-1][:2]
    fig = plt.figure(figsize=(15, 2.7 * (len(series) - 1)))
    grid = fig.add_gridspec(len(series) - 1, 2, width_ratios=(1.15, 1), wspace=0.22, hspace=0.68,
                            left=0.068, right=0.965, top=0.84, bottom=0.11)
    time = fig.add_subplot(grid[:, 0])
    mode = "отдельные серии" if config["separate"] else "чередование реализаций"
    fig.text(0.055, 0.935, f"GPT-2    /    Backward через c_proj и GELU    /    {title}", size=20, weight="bold")
    fig.text(0.055, 0.89, f"{config['gpu']}   ·   FP32   ·   {config['warmup']} прогревов   ·   "
             f"{config['repeats']} замеров   ·   {mode}   ·   B — батч   ·   S — длина текста",
             color="#435268", size=12)

    time.set_title("Время одного backward, мс", loc="left", weight="bold", pad=10)
    x = [int(row["rows"]) for row in rows]
    for name, label, color, fmt in series:
        low, median, high = np.array([
            [float(row[f"{name}_p{q}_ms"]) for row in rows] for q in (10, 50, 90)
        ])
        time.errorbar(x, median, yerr=[median - low, high - median], fmt=fmt,
                      color=color, label=label, linewidth=2, capsize=3,
                      markersize=8 if name == "builtin_gelu" else 5)
    time.set_xscale("log", base=2)
    time.set_yscale("log", base=2)
    low, high = time.get_ylim()
    time.set_ylim(2 ** np.floor(np.log2(low)), 2 ** np.ceil(np.log2(high)))
    time.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}".replace(".", ",")))
    time.xaxis.set_major_formatter("{x:.0f}")
    time.set_xlabel(f"Всего токенов в батче, B × (S + {config['memory_tokens']})", labelpad=10)
    time.grid(color="#E3E9F0")
    time.legend(loc="upper left", frameon=False, fontsize=11)

    for i, (name, label, _, _) in enumerate(series[:-1]):
        plot_speedup(fig.add_subplot(grid[i, 1]), rows, target, name, label)
    for ax in fig.axes:
        ax.spines[:].set_visible(False)
        ax.tick_params(which="both", length=0, pad=7)
    fig.text(0.055, 0.03, "Точки — медианы, отрезки — p10–p90. Обе шкалы логарифмические.", color="#435268")
    fig.text(0.567, 0.03, f"Выше 1× — быстрее {title}. Сравниваются медианы.", color="#435268")
    fig.savefig(results / "benchmark.png", dpi=180)


if __name__ == "__main__":
    main()
