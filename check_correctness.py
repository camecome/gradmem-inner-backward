import math
import os

import torch
import torch.nn.functional as F

from kernel import autotuned_gelu_proj_backward, autotuned_kernel, cublas_gelu_backward, gelu_proj_backward


ATOL = 1e-5
RTOL = 1e-4


def check_gradient(actual: torch.Tensor, expected: torch.Tensor) -> float:
    torch.testing.assert_close(actual, expected, atol=ATOL, rtol=RTOL)
    return (actual - expected).abs().max().item()


def check_case(batch: int, tokens: int, hidden: int, width: int, device: str) -> None:
    u = torch.randn(batch, tokens, hidden, device=device, requires_grad=True)
    weight = torch.randn(hidden, width, device=device) / math.sqrt(width)
    dy = torch.randn(batch, tokens, width, device=device)

    # Match GPT-2's gelu_new expression in transformers 4.51.3.
    a = 0.5 * u * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (u + 0.044715 * u.pow(3))))
    expected, = torch.autograd.grad(a @ weight, u, grad_outputs=dy)
    builtin = F.gelu(u, approximate="tanh") @ weight
    gradients = {
        "builtin_gelu": torch.autograd.grad(builtin, u, grad_outputs=dy)[0],
        "triton": gelu_proj_backward(dy, weight, u.detach()),
        "cublas_triton": cublas_gelu_backward(dy, weight, u.detach()),
    }
    if u.is_cuda:
        gradients["autotuned"] = autotuned_gelu_proj_backward(dy, weight, u.detach())
        print(f"Best config: {autotuned_kernel.best_config}")
    for name, actual in gradients.items():
        error = check_gradient(actual, expected)
        print(f"{name} {batch=} {tokens=} {hidden=} {width=} max_abs={error:.3e}")


if __name__ == "__main__":
    device = "cpu" if os.environ.get("TRITON_INTERPRET") == "1" else "cuda"
    print(f"device={device}")
    torch.manual_seed(143)
    torch.set_float32_matmul_precision("highest")
    check_case(1, 1, 64, 32, device)
    check_case(2, 19, 97, 49, device)
    check_case(2, 136, 3072, 768, device)
