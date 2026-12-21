import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import transformers
import triton
from transformers.pytorch_utils import Conv1D

from benchmark_utils import (
    BATCH_SIZES, COMPILE_BACKENDS, CONTEXT_LENGTHS, MEMORY_TOKENS, REPEATS, SEED, WARMUP,
    balanced_orders, write_csv,
)
from check_correctness import ATOL, RTOL, check_gradient
from gradmem_mlp import GeluProj, Projection, compile_gelu_proj, gelu_proj
from kernel import (
    autotuned_gelu_proj_backward,
    autotuned_kernel,
    cublas_gelu_backward,
    gelu_proj_backward,
)


WIDTH = 768
HIDDEN = 3072


def benchmark_case(
    batch: int, context: int, proj: Conv1D, separate: bool,
    compiled: Projection | None, check_only: bool, warmup: int, repeats: int,
) -> tuple[dict, list[dict]]:
    tokens = context + MEMORY_TOKENS
    u = torch.randn(batch, tokens, HIDDEN, device="cuda", requires_grad=True)
    dy = torch.randn(batch, tokens, WIDTH, device="cuda")
    forwards = {
        "pytorch": lambda: gelu_proj(u, proj),
        "builtin_gelu": lambda: proj(F.gelu(u, approximate="tanh")),
        "triton": lambda: GeluProj.apply(u, proj, gelu_proj_backward),
        "cublas_triton": lambda: GeluProj.apply(u, proj, cublas_gelu_backward),
        "autotuned": lambda: GeluProj.apply(u, proj, autotuned_gelu_proj_backward),
    }

    def backward(y: torch.Tensor) -> torch.Tensor:
        return torch.autograd.grad(y, u, dy, retain_graph=compiled is None)[0]

    if compiled is not None:
        torch.compiler.reset()

        def compiled_forward():
            torch.compiler.cudagraph_mark_step_begin()
            return compiled(u, proj)

        forwards["compiled"] = compiled_forward
        # Exercise warmup and capture before checking replay.
        for _ in range(2):
            backward(compiled_forward())

    # CUDA Graphs need a fresh forward for each backward. Use the same protocol for all variants.
    saved = {name: fn() for name, fn in forwards.items()} if compiled is None else {}

    def forward(name: str) -> torch.Tensor:
        return saved[name] if saved else forwards[name]()

    shape = dict(batch=batch, context=context, tokens=tokens, rows=batch * tokens)
    summary = shape.copy()
    expected = backward(forward("pytorch"))
    for name in forwards:
        if name != "pytorch":
            summary[f"{name}_max_abs_error"] = check_gradient(backward(forward(name)), expected)
    del expected
    best = autotuned_kernel.best_config
    summary.update(
        best.kwargs, num_warps=best.num_warps, num_stages=best.num_stages,
        tuning_seconds=autotuned_kernel.bench_time,
    )

    if check_only:
        return summary, []

    events = {
        name: [
            (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            for _ in range(repeats)
        ]
        for name in forwards
    }
    # Initialize the events before timing, since CUDA creates them lazily.
    for pairs in events.values():
        for start, end in pairs:
            start.record()
            end.record()

    groups = [(name,) for name in forwards] if separate else [tuple(forwards)]
    samples = [dict(**shape, repeat=i) for i in range(repeats)]
    for group in groups:
        orders = balanced_orders(group)
        for _ in range(warmup):
            for name in group:
                backward(forward(name))
        torch.cuda.synchronize()

        for i in range(repeats):
            for name in orders[i % len(orders)]:
                start, end = events[name][i]
                y = forward(name)
                start.record()
                backward(y)
                end.record()
                del y
        torch.cuda.synchronize()
        if not separate:
            for i, sample in enumerate(samples):
                sample["order"] = " ".join(orders[i % len(orders)])
    for name, pairs in events.items():
        times = [start.elapsed_time(end) for start, end in pairs]
        for sample, ms in zip(samples, times):
            sample[f"{name}_ms"] = ms
        percentiles = (10, 50, 90)
        for q, ms in zip(percentiles, np.percentile(times, percentiles)):
            summary[f"{name}_p{q}_ms"] = float(ms)
    for name in forwards:
        median = summary[f"{name}_p50_ms"]
        if name != "pytorch":
            summary[f"{name}_vs_pytorch"] = summary["pytorch_p50_ms"] / median
    target = "compiled" if compiled is not None else "autotuned"
    for name in forwards:
        if name not in ("pytorch", target):
            summary[f"{target}_vs_{name}"] = summary[f"{name}_p50_ms"] / summary[f"{target}_p50_ms"]
    return summary, samples


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--separate", action="store_true", help="Run short inputs in separate series")
    parser.add_argument("--compile-backend", choices=COMPILE_BACKENDS)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--batches", nargs="+", type=int)
    parser.add_argument("--contexts", nargs="+", type=int)
    parser.add_argument("--warmup", type=int, default=WARMUP)
    parser.add_argument("--repeats", type=int, default=REPEATS)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    separate = args.separate
    batches = args.batches or ((1, 2, 4) if separate else BATCH_SIZES)
    lengths = args.contexts or ((64, 128) if separate else CONTEXT_LENGTHS)
    output = Path("runs/operation")
    if separate:
        output = output / "separate"
    output = args.output or (output / "validation" if args.check_only else output)
    output.mkdir(parents=True, exist_ok=True)
    if os.environ.get("TRITON_INTERPRET") == "1":
        raise RuntimeError("Disable the Triton interpreter for GPU timing")
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("highest")
    proj = Conv1D(WIDTH, HIDDEN).requires_grad_(False).cuda()
    compiled = compile_gelu_proj(args.compile_backend) if args.compile_backend else None
    metadata = dict(
        gpu=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
        transformers=transformers.__version__, triton=triton.__version__, numpy=np.__version__,
        dtype=str(proj.weight.dtype), tf32=torch.backends.cuda.matmul.allow_tf32,
        batch_sizes=batches, context_lengths=lengths, memory_tokens=MEMORY_TOKENS,
        separate=separate, compile_backend=args.compile_backend, check_only=args.check_only,
        fresh_forward=compiled is not None, compile_scope="gelu_new + c_proj" if compiled else None,
        configs=[
            dict(c.kwargs, num_warps=c.num_warps, num_stages=c.num_stages)
            for c in autotuned_kernel.configs
        ],
        width=WIDTH, hidden=HIDDEN, warmup=args.warmup, repeats=args.repeats, seed=SEED, atol=ATOL, rtol=RTOL,
    )
    summaries = []
    for batch in reversed(batches):
        for context in reversed(lengths):
            summary, samples = benchmark_case(
                batch, context, proj, separate, compiled, args.check_only, args.warmup, args.repeats
            )
            summaries.append(summary)
            if args.check_only:
                write_csv(output / "correctness.csv", summaries)
                print(f"B={batch} S={context} gradients OK", flush=True)
                continue
            write_csv(output / "timings.csv", samples, append=len(summaries) > 1)
            write_csv(output / "summary.csv", summaries)
            names = [key.removesuffix("_ms") for key in samples[0] if key.endswith("_ms")]
            times = "  ".join(f"{n} {summary[f'{n}_p50_ms']:.4f} ms" for n in names)
            print(f"B={batch} S={context}  {times}", flush=True)

    metadata["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    for key in summaries[0]:
        if "_vs_" in key:
            ratios = [r[key] for r in summaries]
            wins = sum(r > 1 for r in ratios)
            print(f"{key}: {np.median(ratios):.3f}x median, {wins}/{len(ratios)} wins")


if __name__ == "__main__":
    main()
