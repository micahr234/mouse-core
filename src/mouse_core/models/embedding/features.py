"""Field-specific numeric projections and one shared position projection."""
from collections.abc import Sequence
from typing import cast
import torch
from torch import nn
from .fourier import FourierFeatures
from .linear import LinearFeatures
from .position import validate_position_tensors



def validate_content_tokens(token_ids, numeric_mask):
    """The -1 content sentinel denotes a numeric-only position, never a table row."""
    missing = token_ids == -1
    if bool((token_ids < -1).any()):
        raise ValueError("Content token IDs must be nonnegative or -1 for numeric inputs")
    if bool(missing.any()) and (numeric_mask is None or numeric_mask.shape != token_ids.shape
                               or numeric_mask.dtype != torch.bool or numeric_mask.device != token_ids.device
                               or bool((missing & ~numeric_mask).any())):
        raise ValueError("Content token ID -1 requires a numeric input")


def validate_embedding_scales(scales, tokens, *components):
    """Validate optional broadcast weights without changing vector magnitudes."""
    if scales is None:
        return
    if (not isinstance(scales, torch.Tensor) or scales.ndim != 2
            or scales.shape[0] != tokens.numel() or scales.device != tokens.device
            or not scales.is_floating_point() or not bool(scales.isfinite().all())
            or bool((scales < 0).any())
            or any(value is not None and value.shape != scales.shape for value in components)):
        raise ValueError("Embedding scales must be finite nonnegative [tokens, components] matching additions")

class FeatureAdditions(nn.Module):
    """Add scalar features once at the input of the transformer.

    Each numeric input identity owns a learned projection. Repeated values,
    events, and vector elements from that input reuse it. Position tokens share
    one separate projection, including across named token embedding tables.
    """
    def __init__(self, *, hidden_dim: int, numeric_field_names: Sequence[str] = (),
                 numeric_encoding: str = "fourier", position_encoding: str | None = None):
        super().__init__()
        self.numeric_field_names = tuple(numeric_field_names)
        if (any(not isinstance(name, str) or not name for name in self.numeric_field_names)
                or len(set(self.numeric_field_names)) != len(self.numeric_field_names)):
            raise ValueError("numeric_field_names must contain unique nonempty identities")
        encoders = {"fourier": FourierFeatures, "linear": LinearFeatures}
        if numeric_encoding not in encoders:
            raise ValueError("numeric_encoding must be fourier or linear")
        if position_encoding is not None and position_encoding not in encoders:
            raise ValueError("position_encoding must be None, fourier or linear")
        self.numeric_encoding = numeric_encoding
        self.position_encoding = position_encoding
        self.numeric = cast(Sequence[FourierFeatures | LinearFeatures],
                            nn.ModuleList(encoders[numeric_encoding](hidden_dim=hidden_dim)
                                          for _ in self.numeric_field_names))
        self.position = (None if position_encoding is None else
                         encoders[position_encoding](hidden_dim=hidden_dim))

    def scale_initial_weights(self, rms):
        with torch.no_grad():
            for module in self.numeric:
                cast(FourierFeatures | LinearFeatures, module).proj.weight.mul_(rms)
            if self.position is not None:
                self.position.proj.weight.mul_(rms)

    def forward(self, embeddings, *, tokens, numeric_values=None, numeric_mask=None,
                numeric_field_ids=None, numeric_field_names=(), position_values=None, position_mask=None,
                embedding_numeric_values=None, embedding_numeric_ids=None, embedding_scales=None):
        if (numeric_values is None) != (numeric_mask is None):
            raise ValueError("numeric_values and numeric_mask must be supplied together")
        if numeric_values is not None and numeric_mask is not None:
            for value in (numeric_values, numeric_mask):
                if not isinstance(value, torch.Tensor):
                    raise TypeError("Numeric values and mask must be tensors")
                if value.shape != tokens.shape or value.device != tokens.device:
                    raise ValueError("Numeric tensors must match token shape and device")
            if numeric_mask.dtype != torch.bool:
                raise TypeError("numeric_mask must be a boolean tensor")
            if bool(numeric_mask.any()):
                if not self.numeric or tuple(numeric_field_names) != self.numeric_field_names:
                    raise ValueError("Numeric input field identities must match configured projections")
                if not isinstance(numeric_field_ids, torch.Tensor):
                    raise ValueError("Numeric tokens require numeric_field_ids")
                if (numeric_field_ids.shape != tokens.shape or numeric_field_ids.device != tokens.device
                        or numeric_field_ids.dtype != torch.long):
                    raise ValueError("numeric_field_ids must be int64 matching token shape and device")
                if (bool((numeric_field_ids[~numeric_mask] != -1).any())
                        or bool((numeric_field_ids[numeric_mask] < 0).any())
                        or bool((numeric_field_ids[numeric_mask] >= len(self.numeric)).any())):
                    raise ValueError("numeric_field_ids must identify numeric projections; other tokens use -1")
                embeddings = self._add_numeric(embeddings, numeric_values, numeric_field_ids, None)
        if (embedding_numeric_values is None) != (embedding_numeric_ids is None):
            raise ValueError("Numeric embedding additions require values and encoder IDs together")
        if embedding_numeric_values is not None:
            assert embedding_numeric_ids is not None
            values, ids = embedding_numeric_values, embedding_numeric_ids
            if (values.ndim != 2 or values.shape != ids.shape or len(values) != len(tokens)
                    or ids.dtype != torch.long or values.device != tokens.device or ids.device != tokens.device
                    or bool(((ids < -1) | (ids >= len(self.numeric))).any()) or not bool(values.isfinite().all())):
                raise ValueError("Invalid numeric embedding additions")
            if bool((ids >= 0).any()) and tuple(numeric_field_names) != self.numeric_field_names:
                raise ValueError("Numeric encoder identities must match configured projections")
            for column in range(values.shape[1]):
                scales = None if embedding_scales is None else embedding_scales[:, column]
                embeddings = self._add_numeric(embeddings, values[:, column], ids[:, column], scales)
        validate_position_tensors(tokens, position_values, position_mask)
        if position_values is not None and position_mask is not None and bool(position_mask.any()):
            if self.position is None:
                raise RuntimeError("Position values require position_encoding on the embedding")
            rows = position_mask.nonzero().flatten()
            addition = self.position(position_values[rows].to(embeddings.device, non_blocking=True))
            embeddings = embeddings.index_add(0, rows.to(embeddings.device, non_blocking=True),
                                               addition.to(embeddings.dtype))
        return embeddings

    def _add_numeric(self, embeddings: torch.Tensor, values: torch.Tensor, ids: torch.Tensor,
                     scales: torch.Tensor | None) -> torch.Tensor:
        """Project by field, then scatter one column of disjoint additions."""
        device = embeddings.device
        rows, additions = [], []
        if not len(ids):
            return embeddings
        # Shared features (e.g. a timestamp on every token) need no scatter.
        if (ids == ids[0]).all():
            field = int(ids[0])
            if field < 0:
                return embeddings
            addition = self.numeric[field](values.to(device, non_blocking=True))
            if scales is not None:
                addition = addition * scales[:, None].to(device, non_blocking=True)
            return embeddings + addition.to(embeddings.dtype)
        for field in ids[ids >= 0].unique().tolist():
            selected = (ids == field).nonzero().flatten()
            addition = self.numeric[field](values[selected].to(device, non_blocking=True))
            if scales is not None:
                addition = addition * scales[selected, None].to(device, non_blocking=True)
            rows.append(selected)
            additions.append(addition.to(embeddings.dtype))
        if not rows:
            return embeddings
        indices = torch.cat(rows).to(device, non_blocking=True)
        return embeddings.index_add(0, indices, torch.cat(additions))
