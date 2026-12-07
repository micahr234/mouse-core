"""Width-derived Fourier features for bounded scalar inputs."""
import torch
from torch import nn


def check_hidden_dim(hidden_dim):
    if type(hidden_dim) is not int or hidden_dim < 1:
        raise ValueError("hidden_dim must be a positive integer")
    return hidden_dim


class FourierFeatures(nn.Module):
    """One sine/cosine pair per two hidden channels, then a learned projection.

    For K = ceil(hidden_dim / 2), phases are pi * (k / K) * (x + 1) / 2
    for k = 1..K, where fixed tokenizer bounds map physical values to x in [-1, 1].
    The highest phase reaches pi at the upper bound, regardless of model width.
    More channels give denser frequencies, not a higher maximum frequency.
    Initial expected output RMS is one for every input; the embedding container
    scales it to its token table RMS. There is no forward normalization.
    """
    bands: torch.Tensor

    def __init__(self, *, hidden_dim: int):
        super().__init__()
        self.num_bands = (check_hidden_dim(hidden_dim) + 1) // 2
        self.register_buffer("bands", torch.pi * torch.arange(1, self.num_bands + 1, dtype=torch.float64) / self.num_bands, persistent=False)
        self.proj = nn.Linear(2 * self.num_bands, hidden_dim, bias=False, dtype=torch.float32)
        nn.init.normal_(self.proj.weight, std=self.num_bands ** -0.5)

    def forward(self, values):
        if values.ndim != 1:
            raise ValueError("FourierFeatures expected a 1-D values tensor")
        angles = ((values.to(torch.float64) + 1) / 2).unsqueeze(-1) * self.bands
        features = torch.cat((angles.sin(), angles.cos()), dim=-1)
        return self.proj(features.to(self.proj.weight.dtype))
