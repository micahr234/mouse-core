"""Token embeddings with independent optional measurement and position additions."""

from __future__ import annotations

import math
from numbers import Real
from pathlib import Path
from collections.abc import Sequence
from typing import Any

import torch
from torch import nn

from mouse_core.models.embedding.features import FeatureAdditions, validate_embedding_scales, validate_content_tokens
from mouse_core.models.embedding.pretrained import load_token_table


class Embedding(nn.Module):
    """Prepared token tensors to embeddings ``[L, D]``; no device transfer.

    The table and optional numeric Fourier module belong to this stage.
    Load only the token table with ``pretrained=`` or create one with
    ``vocab_size=`` and ``hidden_dim=``. ``init_rms=`` sets the expected RMS of
    a new zero-mean Gaussian table (default 1.0); it is initialization only,
    not forward normalization. It cannot be supplied with pretrained weights.
    ``numeric_encoding="fourier"`` (or ``"linear"``) adds trainable
    numeric features with one learned projection per numeric input field.
    Supply numeric_field_names from the tokenizer. Initial weights match the token table RMS.
    ``position_encoding="fourier"`` (or ``"linear"``) enables a separate trainable projection of scalar
    context, added wherever ``position_mask`` is true. Missing values add nothing;
    zero and negative values are valid. It is independent of the numeric projection.
    All embedding parameters are float32.
    The caller moves inputs to the model's device before calling this module.
    """

    def __init__(
        self, *, pretrained: str | Path | None = None,
        vocab_size: int | None = None, hidden_dim: int | None = None,
        init_rms: float | None = None,
        numeric_encoding: str = "fourier", position_encoding: str | None = None,
        numeric_field_names: Sequence[str] = (),
        hub_kwargs: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        if init_rms is not None:
            if (isinstance(init_rms, bool) or not isinstance(init_rms, Real)
                    or not math.isfinite(init_rms) or init_rms <= 0):
                raise ValueError("init_rms must be a finite positive number")
            if pretrained is not None:
                raise ValueError("init_rms only applies to new tables; omit it with pretrained weights")
        if pretrained is not None:
            table = load_token_table(pretrained, hub_kwargs or {})
            if vocab_size is not None and vocab_size != table.num_embeddings:
                raise ValueError("vocab_size does not match the pretrained token table.")
            if hidden_dim is not None and hidden_dim != table.embedding_dim:
                raise ValueError("hidden_dim does not match the pretrained token table.")
        else:
            for name, value in (("vocab_size", vocab_size), ("hidden_dim", hidden_dim)):
                if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                    raise ValueError(f"{name} must be a positive integer when pretrained is omitted.")
            assert vocab_size is not None and hidden_dim is not None
            table = nn.Embedding(vocab_size, hidden_dim, dtype=torch.float32)
            if init_rms is not None:
                with torch.no_grad():
                    table.weight.mul_(float(init_rms))
        self.embed_tokens = table
        self.hidden_dim = table.embedding_dim
        self.vocab_size = table.num_embeddings
        self.features = FeatureAdditions(
            hidden_dim=self.hidden_dim, numeric_field_names=numeric_field_names,
            numeric_encoding=numeric_encoding, position_encoding=position_encoding,
        )
        rms = (torch.linalg.vector_norm(table.weight.detach()) / table.weight.numel() ** 0.5)
        self.features.scale_initial_weights(rms)

    def resize_token_embeddings(self, vocab_size: int) -> None:
        """Grow for registered special tokens before constructing an optimizer.

        Existing rows are preserved. New rows start at the pretrained mean.
        Call this before loading a checkpoint that contains the expanded table.
        """
        if type(vocab_size) is not int or vocab_size < self.vocab_size:
            raise ValueError("vocab_size must be an integer at least as large as the existing table")
        if vocab_size == self.vocab_size:
            return
        old = self.embed_tokens.weight
        table = nn.Embedding(vocab_size, self.hidden_dim, device=old.device, dtype=old.dtype)
        with torch.no_grad():
            table.weight[:self.vocab_size].copy_(old)
            table.weight[self.vocab_size:].copy_(old.mean(dim=0))
        table.weight.requires_grad_(old.requires_grad)
        self.embed_tokens = table
        self.vocab_size = vocab_size

    def forward(
        self, token_ids: torch.Tensor, *, numeric_values: torch.Tensor | None = None,
        numeric_mask: torch.Tensor | None = None,
        numeric_field_ids: torch.Tensor | None = None, numeric_field_names: Sequence[str] = (),
        position_values: torch.Tensor | None = None, position_mask: torch.Tensor | None = None,
        tokenizer_ids: torch.Tensor | None = None, tokenizer_names: Sequence[str] = ("default",),
        embedding_token_ids=None, embedding_tokenizer_ids=None, embedding_numeric_values=None, embedding_numeric_ids=None, embedding_scales=None,
    ) -> torch.Tensor:
        """Look up IDs and add each optional feature only at its masked positions."""
        if not isinstance(token_ids, torch.Tensor):
            raise TypeError("Embedding expects tensor token_ids.")
        if len(tokenizer_names) != 1:
            raise ValueError("Multiple tokenizers require MultiEmbedding with one table per tokenizer")
        if tokenizer_ids is not None:
            if (tokenizer_ids.shape != token_ids.shape or tokenizer_ids.dtype != torch.long
                    or tokenizer_ids.device != token_ids.device or bool((tokenizer_ids != 0).any())):
                raise ValueError("Single Embedding requires tokenizer_ids of zero matching token_ids")
        if token_ids.device != self.embed_tokens.weight.device:
            raise ValueError("input tensors and embedding weights must be on the same device")
        validate_content_tokens(token_ids, numeric_mask)
        output = self.embed_tokens(token_ids.clamp_min(0))
        output = output.masked_fill((token_ids == -1).unsqueeze(-1), 0)
        validate_embedding_scales(embedding_scales, token_ids, embedding_token_ids, embedding_numeric_ids)
        if (embedding_token_ids is None) != (embedding_tokenizer_ids is None):
            raise ValueError("Embedding token IDs and tokenizer routes must be supplied together")
        if embedding_token_ids is not None:
            assert embedding_tokenizer_ids is not None
            if (embedding_token_ids.ndim != 2
                    or embedding_token_ids.shape != embedding_tokenizer_ids.shape
                    or embedding_token_ids.shape[0] != token_ids.numel()
                    or embedding_token_ids.dtype != torch.long or embedding_tokenizer_ids.dtype != torch.long
                    or embedding_token_ids.device != token_ids.device
                    or embedding_tokenizer_ids.device != token_ids.device
                    or bool((embedding_token_ids < -1).any())
                    or bool(((embedding_token_ids == -1) != (embedding_tokenizer_ids == -1)).any())):
                raise ValueError("Invalid categorical embedding additions")
            if bool(((embedding_tokenizer_ids != -1) & (embedding_tokenizer_ids != 0)).any()):
                raise ValueError("Single Embedding additions must use its own tokenizer")
            for column in range(embedding_token_ids.shape[1]):
                chosen = embedding_tokenizer_ids[:, column] == 0
                addition = self.embed_tokens(embedding_token_ids[chosen, column])
                if embedding_scales is not None:
                    addition = addition * embedding_scales[chosen, column, None]
                output[chosen] = output[chosen] + addition
        return self.features(
            output, tokens=token_ids, numeric_values=numeric_values, numeric_mask=numeric_mask,
            numeric_field_ids=numeric_field_ids, numeric_field_names=numeric_field_names,
            position_values=position_values, position_mask=position_mask,
            embedding_numeric_values=embedding_numeric_values, embedding_numeric_ids=embedding_numeric_ids,
            embedding_scales=embedding_scales,
        )
