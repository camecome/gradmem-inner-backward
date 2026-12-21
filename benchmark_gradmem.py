import argparse
import json
from itertools import product
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch
import transformers
import triton
from torch.autograd import grad

import gradmem_mlp
from benchmark_utils import (
    BATCH_SIZES, COMPILE_BACKENDS, CONTEXT_LENGTHS, MEMORY_TOKENS, REPEATS, SEED, WARMUP,
    balanced_orders, write_csv,
)
from check_correctness import ATOL, RTOL
from external.grad_memgpt import GradMemGPT, GradMemGPTConfig
from gradmem_mlp import InferenceMLP, compile_gelu_proj
from kernel import cublas_gelu_backward


INNER_LR = 0.4
QUERY_LENGTH = 1
REL_L2_LIMIT = 1e-4


def load_model(gpt2: Path) -> GradMemGPT:
    config = GradMemGPTConfig(
        pretrained_model=str(gpt2),
        n_mem_tokens=MEMORY_TOKENS,
        K=1,
        lr=INNER_LR,
        use_mem_proj=True,
        mem_proj_mode="proj",
        use_write_head=True,
        grad_mode="none",
        attn_implementation="eager",
    )
    model = GradMemGPT(config).eval().requires_grad_(False).cuda()
    if model.model.config.activation_function != "gelu_new":
        raise ValueError("This benchmark requires GPT-2 with gelu_new")
    return model


def make_batch(model: GradMemGPT, batch: int, context: int) -> dict[str, torch.Tensor]:
    config = model.model.config
    generator = torch.Generator().manual_seed(SEED)

    def tokens(length: int) -> torch.Tensor:
        ids = torch.randint(config.vocab_size - 1, (batch, length), generator=generator)
        return (ids + (ids >= config.pad_token_id)).cuda()

    return {"context_input_ids": tokens(context), "query_input_ids": tokens(QUERY_LENGTH)}


def select_mlp(blocks, layers) -> None:
    for block, mlp in zip(blocks, layers, strict=True):
        block.mlp = mlp


def check_forward(model, inputs, backend):
    gradients = []
    kernel_calls = 0

    def capture_grad(*args, **kwargs):
        assert not kwargs["create_graph"] and not kwargs["retain_graph"]
        result = grad(*args, **kwargs)
        gradients.append(result[0].detach())
        return result

    def counted_backward(dy, weight, u):
        nonlocal kernel_calls
        kernel_calls += 1
        return cublas_gelu_backward(dy, weight, u)

    with patch.object(torch.autograd, "grad", capture_grad), patch.object(
        gradmem_mlp, "cublas_gelu_backward", counted_backward
    ):
        result = model(input_ids=inputs, return_mem=True)
    assert kernel_calls == (model.model.config.n_layer if backend == "cublas_triton" else 0)
    gradient, = gradients
    return dict(
        inner_loss=result["inner_loop_stats"]["inner_loss"],
        gradient=gradient, memory=result["mem"].detach(), logits=result["predictions"],
    )


def compare(actual, reference):
    metrics = {}
    for key, expected in reference.items():
        if key != "logits":
            torch.testing.assert_close(actual[key], expected, atol=ATOL, rtol=RTOL)
        diff = actual[key] - expected
        metrics[f"{key}_max_abs"] = diff.abs().max().item()
        metrics[f"{key}_rel_l2"] = (diff.norm() / expected.norm().clamp_min(1e-12)).item()
    metrics["top1_changed"] = (actual["logits"].argmax(-1) != reference["logits"].argmax(-1)).sum().item()
    return metrics


def check_case(model, inputs, variants):
    blocks = model.model.transformer.h
    select_mlp(blocks, variants["pytorch"])
    reference = check_forward(model, inputs, "pytorch")
    assert reference["gradient"].norm() > 0
    torch.testing.assert_close(reference["memory"], model.mem - INNER_LR * reference["gradient"])
    checks = []
    for name, layers in variants.items():
        if name == "pytorch":
            continue
        select_mlp(blocks, layers)
        if name == "compiled":
            # Run tracing and graph capture outside the autograd instrumentation.
            torch.compiler.reset()
            for _ in range(2):
                torch.compiler.cudagraph_mark_step_begin()
                model(input_ids=inputs, return_mem=True)
            torch.compiler.cudagraph_mark_step_begin()
        actual = check_forward(model, inputs, name)
        checks.append(dict(backend=name, **compare(actual, reference)))
    return checks


def benchmark_case(model, inputs, variants, warmup, repeats, *, sync_before_grad: bool = False):
    blocks = model.model.transformer.h
    orders = balanced_orders(tuple(variants))
    inner_start = torch.cuda.Event(enable_timing=True)
    inner_end = torch.cuda.Event(enable_timing=True)

    def timed_grad(*args, **kwargs):
        if sync_before_grad:
            torch.cuda.synchronize()
        inner_start.record()
        result = grad(*args, **kwargs)
        inner_end.record()
        return result

    samples = []
    with patch.object(torch.autograd, "grad", timed_grad):
        for i in range(-warmup, repeats):
            for position, name in enumerate(orders[i % len(orders)]):
                select_mlp(blocks, variants[name])
                torch.cuda.synchronize()
                start = perf_counter()
                if name == "compiled":
                    torch.compiler.cudagraph_mark_step_begin()
                output = model(input_ids=inputs, return_mem=True)
                torch.cuda.synchronize()
                inference_ms = (perf_counter() - start) * 1000
                del output
                if i >= 0:
                    samples.append(dict(
                        repeat=i, position=position, backend=name,
                        inner_ms=inner_start.elapsed_time(inner_end), inference_ms=inference_ms,
                    ))
    return samples


def summarize(samples, variants):
    summary = {}
    for name in variants:
        for metric in ("inner", "inference"):
            times = [r[f"{metric}_ms"] for r in samples if r["backend"] == name]
            assert min(times) > 0
            for q in (10, 50, 90):
                summary[f"{name}_{metric}_p{q}_ms"] = float(np.percentile(times, q))
            if name != "pytorch":
                baseline = summary[f"pytorch_{metric}_p50_ms"]
                summary[f"{name}_{metric}_speedup"] = baseline / summary[f"{name}_{metric}_p50_ms"]
    if "compiled" in variants:
        for metric in ("inner", "inference"):
            for name in variants:
                if name not in ("pytorch", "compiled"):
                    base = summary[f"{name}_{metric}_p50_ms"]
                    summary[f"compiled_{metric}_vs_{name}"] = base / summary[f"compiled_{metric}_p50_ms"]
    return summary


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpt2", type=Path, default=Path("external/gpt2"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--compile-backend", choices=COMPILE_BACKENDS)
    parser.add_argument("--batches", nargs="+", type=int, default=BATCH_SIZES)
    parser.add_argument("--contexts", nargs="+", type=int, default=CONTEXT_LENGTHS)
    parser.add_argument("--warmup", type=int, default=WARMUP)
    parser.add_argument("--repeats", type=int, default=REPEATS)
    parser.add_argument(
        "--sync-before-grad", action="store_true",
        help="Wait for WRITE forward to finish before timing inner backward, as in the profiling notebook.",
    )
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if args.output is None:
        args.output = Path("runs/gradmem")
        if args.check_only:
            args.output /= "validation"
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("highest")
    model = load_model(args.gpt2)
    original = [block.mlp for block in model.model.transformer.h]
    variants = {
        "pytorch": original,
        "builtin_gelu": [InferenceMLP(mlp, use_triton=False).eval() for mlp in original],
        "cublas_triton": [InferenceMLP(mlp, use_triton=True).eval() for mlp in original],
    }
    if args.compile_backend:
        compiled = compile_gelu_proj(args.compile_backend)
        variants["compiled"] = [InferenceMLP(mlp, compiled=compiled).eval() for mlp in original]

    metadata = dict(
        gpu=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
        transformers=transformers.__version__, triton=triton.__version__, numpy=np.__version__,
        dtype=str(model.mem.dtype), tf32=torch.backends.cuda.matmul.allow_tf32,
        sync_before_grad=args.sync_before_grad,
        seed=SEED, gpt2=args.gpt2.name, metatrained=False, memory_tokens=MEMORY_TOKENS,
        K=model.K, lr=INNER_LR, attention=model.attn_implementation, query_length=QUERY_LENGTH,
        batches=args.batches, contexts=args.contexts, warmup=args.warmup, repeats=args.repeats,
        check_only=args.check_only, layers=len(original), relative_l2_limit=REL_L2_LIMIT,
        atol=ATOL, rtol=RTOL,
        compile_backend=args.compile_backend, variants=list(variants),
        compile_scope="gelu_new + c_proj" if args.compile_backend else None,
    )
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(metadata, flush=True)

    checks, summaries = [], []
    for batch, context in product(sorted(args.batches, reverse=True), sorted(args.contexts, reverse=True)):
        shape = dict(batch=batch, context=context)
        inputs = make_batch(model, batch, context)
        torch.cuda.reset_peak_memory_stats()
        results = check_case(model, inputs, variants)
        checks.extend(dict(**shape, **row) for row in results)
        write_csv(args.output / "correctness.csv", checks)
        peak = torch.cuda.max_memory_allocated()
        print(f"B={batch} S={context} peak={peak / 2**30:.2f} GiB", flush=True)
        for row in results:
            print(f"  {row['backend']} dM rel={row['gradient_rel_l2']:.3g} "
                  f"logits rel={row['logits_rel_l2']:.3g}", flush=True)
            for key, value in row.items():
                if key.endswith("_rel_l2") and not value <= REL_L2_LIMIT:
                    raise RuntimeError(f"{row['backend']} {key}={value} exceeds {REL_L2_LIMIT}")
        if args.check_only:
            continue

        samples = benchmark_case(
            model, inputs, variants, args.warmup, args.repeats, sync_before_grad=args.sync_before_grad
        )
        summary = summarize(samples, variants)
        summaries.append(dict(**shape, peak_bytes=peak, **summary))
        rows = [dict(**shape, **row) for row in samples]
        write_csv(args.output / "timings.csv", rows, append=len(summaries) > 1)
        write_csv(args.output / "summary.csv", summaries)
        for name in variants:
            print(f"  {name} inner {summary[f'{name}_inner_p50_ms']:.3f} ms "
                  f"inference {summary[f'{name}_inference_p50_ms']:.3f} ms", flush=True)
    if summaries:
        for key in summaries[0]:
            if key.endswith("_speedup") or "_vs_" in key:
                print(f"{key} {np.median([r[key] for r in summaries]):.3f}x median")


if __name__ == "__main__":
    main()
