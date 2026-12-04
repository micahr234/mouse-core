"""Trainable additive embeddings for optional numeric context."""
import torch


def validate_position_tensors(token_ids, values, mask):
    if (values is None) != (mask is None):
        raise ValueError("position_values and position_mask must be supplied together")
    if values is None:
        return
    if not isinstance(values, torch.Tensor) or not isinstance(mask, torch.Tensor):
        raise TypeError("position_values and position_mask must be tensors")
    if values.shape != token_ids.shape or mask.shape != token_ids.shape:
        raise ValueError("Position tensors must match token_ids shape")
    if values.device != token_ids.device or mask.device != token_ids.device:
        raise ValueError("Position tensors must match token_ids device")
    if mask.dtype != torch.bool:
        raise TypeError("position_mask must be boolean")
    if not bool(torch.isfinite(values[mask]).all()):
        raise ValueError("Position values must be finite numeric scalars")
