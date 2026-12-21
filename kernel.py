from functools import partial

import torch
import triton
import triton.language as tl


# GELU derivative
@triton.jit
def _gelu_new_grad(x):
    scale = 0.7978845608028654
    cubic = 0.044715 * x * x
    z = scale * x * (1.0 + cubic)

    # Triton's CPU interpreter cannot call libdevice.tanh.
    exp_term = tl.exp(-2.0 * tl.abs(z))
    tanh_abs = (1.0 - exp_term) / (1.0 + exp_term)
    t = tl.where(z < 0, -tanh_abs, tanh_abs)

    dz = scale * (1.0 + 3.0 * cubic)
    return 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * dz


@triton.jit
def _gelu_proj_backward(
    dy,
    weight,
    u,
    du,
    rows,
    width: tl.constexpr,
    hidden: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    m = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    n = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for start in range(0, width, BLOCK_K):
        k = start + tl.arange(0, BLOCK_K)
        dy_mask = (m[:, None] < rows) & (k[None, :] < width)
        w_mask = (n[:, None] < hidden) & (k[None, :] < width)
        a = tl.load(dy + m[:, None] * width + k[None, :], dy_mask, other=0.0)
        b = tl.load(weight + n[:, None] * width + k[None, :], w_mask, other=0.0)
        acc = tl.dot(a, tl.trans(b), acc, input_precision="ieee")

    offsets = m[:, None] * hidden + n[None, :]
    valid = (m[:, None] < rows) & (n[None, :] < hidden)
    x = tl.load(u + offsets, valid, other=0.0)
    tl.store(du + offsets, acc * _gelu_new_grad(x), valid)


# Each tuple sets the output tile and the number of warps.
TILES = (
    (16, 64, 2),
    (32, 32, 2),
    (32, 64, 2),
    (32, 64, 4),
    (32, 128, 4),
    (64, 32, 2),
    (64, 64, 2),
    (64, 64, 4),
    (64, 128, 4),
    (128, 64, 4),
    (128, 128, 8),
)

autotuned_kernel = triton.autotune(
    configs=[
        triton.Config(dict(BLOCK_M=m, BLOCK_N=n, BLOCK_K=k), num_warps=warps, num_stages=3)
        for m, n, warps in TILES
        for k in (16, 32)
    ],
    key=["rows", "width", "hidden"],
    do_bench=triton.testing.do_bench,
)(_gelu_proj_backward)


def _check_inputs(dy: torch.Tensor, weight: torch.Tensor, u: torch.Tensor) -> None:
    hidden, width = weight.shape
    if u.shape[-1] != hidden or dy.shape != (*u.shape[:-1], width):
        raise ValueError("Expected dy[..., width], weight[hidden, width] and u[..., hidden]")
    if any(t.dtype != torch.float32 or t.device != u.device for t in (dy, weight, u)):
        raise ValueError("Expected FP32 tensors on the same device")


def gelu_proj_backward(
    dy: torch.Tensor, weight: torch.Tensor, u: torch.Tensor, *, autotune: bool = False
) -> torch.Tensor:
    """Return dU for Y = gelu_new(U) @ weight + bias with frozen FP32 weights."""
    _check_inputs(dy, weight, u)
    hidden, width = weight.shape
    rows = u.numel() // hidden
    du = torch.empty_like(u, memory_format=torch.contiguous_format)
    args = (dy.contiguous(), weight.contiguous(), u.contiguous(), du, rows, width, hidden)
    if autotune:

        def grid(meta):
            return triton.cdiv(rows, meta["BLOCK_M"]), triton.cdiv(hidden, meta["BLOCK_N"])

        autotuned_kernel[grid](*args)
    else:
        block_m, block_n, block_k = 32, 64, 32
        grid_size = (triton.cdiv(rows, block_m), triton.cdiv(hidden, block_n))
        _gelu_proj_backward[grid_size](*args, block_m, block_n, block_k)
    return du


autotuned_gelu_proj_backward = partial(gelu_proj_backward, autotune=True)


@triton.jit
def _gelu_backward_inplace(da, u, size, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = offsets < size
    grad = tl.load(da + offsets, valid, other=0.0)
    x = tl.load(u + offsets, valid, other=0.0)
    tl.store(da + offsets, grad * _gelu_new_grad(x), valid)


def cublas_gelu_backward(dy: torch.Tensor, weight: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    _check_inputs(dy, weight, u)
    da = dy @ weight.T
    # Only this backward uses the temporary, so dU can reuse its storage.
    block = 1024
    grid = (triton.cdiv(da.numel(), block),)
    _gelu_backward_inplace[grid](da, u.contiguous(), da.numel(), block)
    return da
