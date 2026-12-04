"""Linear layers and weight-initialisation helpers."""

from __future__ import annotations

import torch
import torch.nn as nn


class ScaledEmbedding(nn.Embedding):
    """``nn.Embedding`` with default ``Normal(0, 1)`` init multiplied by ``scale``."""

    def __init__(self, num_embeddings: int, embedding_dim: int, scale: float = 1.0, **kwargs) -> None:
        super().__init__(num_embeddings, embedding_dim, **kwargs)
        self.weight.data.mul_(scale)


class ScaledLinear(nn.Linear):
    """Linear layer with Kaiming-uniform init multiplied by ``scale``.

    Kaiming-uniform is applied first (``a=sqrt(5)``, same as ``nn.Linear`` default),
    then both weights and bias are multiplied by ``scale`` in-place.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        scale: float,
        bias: bool = True,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__(in_features, out_features, bias=bias, device=device, dtype=dtype)
        sc = float(scale)
        if sc < 0.0:
            raise ValueError(f"scale must be >= 0, got {scale!r}.")
        with torch.no_grad():
            self.weight.mul_(sc)
            if self.bias is not None:
                self.bias.mul_(sc)


class LinearFeatures(nn.Module):
    """Affine scalar embedding with the same initial scale as the Fourier bank.

    Values use the tokenizer's fixed physical bounds, mapped to [-1, 1].
    A constant basis channel keeps zero meaningful. With weights of variance
    1/2 and basis [sqrt(3)*x, 1], expected RMS is one over uniform [-1, 1].
    It varies from sqrt(1/2) at zero to sqrt(2) at either bound; this is not
    per-token normalization. The container applies its table RMS at init.
    """
    def __init__(self, *, hidden_dim: int):
        super().__init__()
        from .fourier import check_hidden_dim
        self.proj = nn.Linear(2, check_hidden_dim(hidden_dim), bias=False, dtype=torch.float32)
        nn.init.normal_(self.proj.weight, std=2 ** -0.5)

    def forward(self, values):
        if values.ndim != 1:
            raise ValueError("LinearFeatures expected a 1-D values tensor")
        values = values.to(self.proj.weight.dtype)
        return self.proj(torch.stack((3 ** .5 * values, torch.ones_like(values)), dim=-1))
