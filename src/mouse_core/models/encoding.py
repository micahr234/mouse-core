"""Decode-cache ownership and tensor layout helpers.

The model implementation calls embedding, backbone, and prediction modules.
This module does not run or own model stages.
"""
from __future__ import annotations
from tensordict import TensorDict

from collections.abc import Sequence
from dataclasses import dataclass

import torch


from mouse_core.models.backbone.continuous_decode import ContinuousDecodeSession


@dataclass
class DecodeCache:
    """KV state carried between ``use_cache=True`` calls.

    Holds one Hugging Face continuous decode session per backbone stage.
    Pass ``out["cache"]`` back as ``cache=``. Call :meth:`close` when the
    rollout is finished to release the HF pool before the next train step.
    """

    sessions: tuple[ContinuousDecodeSession, ...]

    def reset_rows(self, rows: Sequence[int] | None = None) -> None:
        """Restart the given batch rows (all rows when ``None``).

        The rows' next tokens start at position 0 and their KV pages return
        to the shared pool.
        """
        for session in self.sessions:
            session.reset_rows(rows)

    def close(self) -> None:
        """Release every session's KV pool and execution resources."""
        for session in self.sessions:
            session.close()


def prepare_decode(
    *, embeds: torch.Tensor, tokens: TensorDict,
) -> tuple[torch.Tensor, list[int], torch.Tensor, torch.Tensor]:
    """Right-align packed tokens and readouts, including idle decode streams.

    Plan the layout on the input device (normally CPU). Only the destinations,
    gather indices and validity mask are needed alongside the embeddings.
    """
    count = tokens["num_sequences"]
    streams = tokens["sequence_ids"]
    heads = tokens["head_token_ids"]
    if not streams.numel():
        raise ValueError("cached decode requires at least one non-empty row in batch.")
    if (streams.numel() != len(embeds) or streams[0] < 0 or streams[-1] >= count
            or (streams[1:] < streams[:-1]).any()):
        raise ValueError("Cached decoding requires ordered stream IDs matching the embeddings")
    lengths = torch.bincount(streams, minlength=count)
    head_counts = torch.bincount(streams[heads], minlength=count)
    width, max_heads = int(lengths.max()), int(head_counts.max())
    # Each stream's exclusive end maps to the column just past the padded row.
    columns = torch.arange(len(streams), device=streams.device) + width - lengths.cumsum(0)[streams]
    destinations = streams * width + columns
    padded = embeds.new_zeros(count * width, embeds.shape[-1])
    padded[destinations.to(embeds.device, non_blocking=True)] = embeds

    valid = torch.arange(max_heads, device=streams.device) >= max_heads - head_counts[:, None]
    indices = (width - lengths[:, None]).expand(count, max_heads).clone()
    indices[lengths == 0] = 0
    indices[valid] = columns[heads]
    return (padded.view(count, width, -1), lengths.tolist(),
            indices.to(embeds.device, non_blocking=True), valid.to(embeds.device, non_blocking=True))
