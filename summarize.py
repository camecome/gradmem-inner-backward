import argparse
import csv
from pathlib import Path
from statistics import median


def load_times(path: Path) -> dict[tuple[int, int], dict[str, str]]:
    with path.open() as file:
        return {(int(row["batch"]), int(row["context"])): row for row in csv.DictReader(file)}


def speedup(rows, variant: str, metric: str) -> str:
    baseline = f"pytorch_{metric}p50_ms"
    candidate = f"{variant}_{metric}p50_ms"
    if candidate not in next(iter(rows.values())):
        return "—"
    ratios = [float(row[baseline]) / float(row[candidate]) for row in rows.values()]
    return f"{median(ratios):.3f}x"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path, nargs="?", default=Path("results"))
    root = parser.parse_args().directory
    operation = load_times(root / "operation/summary.csv")
    gradmem = load_times(root / "gradmem/summary.csv")
    if not operation or operation.keys() != gradmem.keys():
        raise ValueError("Both summaries must contain the same batch sizes and context lengths")

    print(f"{'Variant':<18} {'Operation':>12} {'Inner':>12} {'Inference':>12}")
    for name in ("pytorch", "triton", "autotuned", "cublas_triton", "builtin_gelu", "compiled"):
        op = speedup(operation, name, "")
        inner = speedup(gradmem, name, "inner_")
        inference = speedup(gradmem, name, "inference_")
        print(f"{name:<18} {op:>12} {inner:>12} {inference:>12}")


if __name__ == "__main__":
    main()
