import csv
from itertools import permutations
from pathlib import Path


BATCH_SIZES = (1, 2, 4, 8)
CONTEXT_LENGTHS = (64, 128, 256, 512)
MEMORY_TOKENS = 8
WARMUP = 100
REPEATS = 1000
SEED = 143
COMPILE_BACKENDS = ("cudagraphs", "inductor")


def balanced_orders(names: tuple[str, ...]) -> list[tuple[str, ...]]:
    # Rotate each order to balance positions even in a partial cycle.
    orders = []
    for tail in permutations(names[1:]):
        order = (names[0], *tail)
        orders.extend(order[i:] + order[:i] for i in range(len(order)))
    return orders


def write_csv(path: Path, rows: list[dict], *, append: bool = False) -> None:
    with path.open("a" if append else "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys(), lineterminator="\n")
        if not append:
            writer.writeheader()
        writer.writerows(rows)
