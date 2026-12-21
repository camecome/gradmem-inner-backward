from collections.abc import Callable

import torch
from torch import nn
from transformers.activations import gelu_new
from transformers.pytorch_utils import Conv1D

from kernel import cublas_gelu_backward


Backward = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]
Projection = Callable[[torch.Tensor, Conv1D], torch.Tensor]


def gelu_proj(u: torch.Tensor, proj: Conv1D) -> torch.Tensor:
    return proj(gelu_new(u))


def compile_gelu_proj(backend: str) -> Projection:
    return torch.compile(gelu_proj, backend=backend, fullgraph=True, dynamic=False)


class GeluProj(torch.autograd.Function):
    @staticmethod
    def forward(ctx, u: torch.Tensor, proj: Conv1D, backward_fn: Backward) -> torch.Tensor:
        ctx.save_for_backward(u, proj.weight)
        ctx.backward_fn = backward_fn
        return gelu_proj(u, proj)

    @staticmethod
    def backward(ctx, dy: torch.Tensor) -> tuple[torch.Tensor, None, None]:
        u, weight = ctx.saved_tensors
        return ctx.backward_fn(dy, weight, u), None, None


class InferenceMLP(nn.Module):
    """GPT-2 MLP for frozen GradMem with first-order WRITE gradients only."""

    def __init__(self, mlp: nn.Module, *, use_triton: bool = False, compiled: Projection | None = None):
        super().__init__()
        if mlp.training or any(p.requires_grad for p in mlp.parameters()):
            raise ValueError("Expected a frozen GPT-2 MLP in eval mode")
        self.c_fc = mlp.c_fc
        self.act = mlp.act if use_triton or compiled is not None else nn.GELU(approximate="tanh")
        self.c_proj = mlp.c_proj
        self.dropout = mlp.dropout
        self.use_triton = use_triton
        self.compiled = compiled

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        u = self.c_fc(hidden_states)
        if self.compiled is not None:
            output = self.compiled(u, self.c_proj)
        elif self.use_triton and u.requires_grad:
            output = GeluProj.apply(u, self.c_proj, cublas_gelu_backward)
        else:
            output = self.c_proj(self.act(u))
        return self.dropout(output)
