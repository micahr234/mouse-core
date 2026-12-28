"""Route each token to the embedding owned by its named tokenizer."""
from typing import cast
from collections.abc import Mapping, Sequence

import torch
from tensordict import TensorDict
from torch import nn

from mouse_core.models.embedding.token import Embedding
from mouse_core.models.embedding.features import FeatureAdditions, validate_embedding_scales, validate_content_tokens


class MultiEmbedding(nn.Module):
    """Independent embedding tables, one per tokenizer, producing ``[L, D]``.

    Build ``embeddings={name: Embedding(...)}`` with the same names used by
    ``Tokenizer(tokenizers=...)``. Tables must have the same hidden dimension,
    but may have different vocabulary sizes. Numeric fields own distinct projections
    on this module; a single position projection is shared across all tables.
    Input token IDs stay local to each vocabulary. Routing is planned on the
    input device, so CPU batches need only upload selected rows and features.
    Each table can be trained or frozen independently using normal PyTorch.
    """

    def __init__(self, *, embeddings: Mapping[str, Embedding],
                 numeric_field_names: Sequence[str] = (), numeric_encoding: str = "fourier",
                 position_encoding: str | None = None) -> None:
        super().__init__()
        if not embeddings or any(not isinstance(name, str) or not name or '.' in name for name in embeddings):
            raise ValueError("embeddings must map nonempty names without dots to Embedding modules")
        if any(not isinstance(module, Embedding) for module in embeddings.values()):
            raise TypeError("Each tokenizer needs an Embedding module")
        if len({module.hidden_dim for module in embeddings.values()}) != 1:
            raise ValueError("All tokenizer embeddings must have the same hidden_dim")
        parameters = [id(parameter) for module in embeddings.values() for parameter in module.parameters()]
        if len(parameters) != len(set(parameters)):
            raise ValueError("Each tokenizer must own independent embedding parameters")
        if any(module.features.numeric or module.features.position is not None for module in embeddings.values()):
            raise ValueError("Configure numeric and position features on MultiEmbedding, not its token tables")
        self.tokenizer_names = tuple(sorted(embeddings))
        self.embeddings = cast(Mapping[str, Embedding], nn.ModuleDict(
            {name: embeddings[name] for name in self.tokenizer_names}))
        self.hidden_dim = embeddings[self.tokenizer_names[0]].hidden_dim
        self.features = FeatureAdditions(
            hidden_dim=self.hidden_dim, numeric_field_names=numeric_field_names,
            numeric_encoding=numeric_encoding, position_encoding=position_encoding,
        )
        tables = [module.embed_tokens.weight.detach() for module in embeddings.values()]
        rms = torch.sqrt(torch.stack([table.square().sum() for table in tables]).sum() / sum(table.numel() for table in tables))
        self.features.scale_initial_weights(rms)

    def embed_packed(self, tokens: TensorDict) -> torch.Tensor:
        """Embed a packed batch without uploading unrelated token metadata."""
        return self(
            tokens["token_ids"], tokenizer_ids=tokens["tokenizer_ids"],
            tokenizer_names=tokens["tokenizer_names"],
            numeric_values=tokens["numeric_values"], numeric_mask=tokens["numeric_mask"],
            numeric_field_ids=tokens["numeric_field_ids"], numeric_field_names=tokens["numeric_field_names"],
            position_values=tokens["position_values"], position_mask=tokens["position_mask"],
            embedding_token_ids=tokens["embedding_token_ids"],
            embedding_tokenizer_ids=tokens["embedding_tokenizer_ids"],
            embedding_numeric_values=tokens["embedding_numeric_values"],
            embedding_numeric_ids=tokens["embedding_numeric_ids"],
            embedding_scales=tokens["embedding_scales"],
        )

    def forward(
        self, token_ids: torch.Tensor, *, tokenizer_ids: torch.Tensor,
        tokenizer_names: Sequence[str], numeric_values: torch.Tensor | None = None,
        numeric_mask: torch.Tensor | None = None,
        numeric_field_ids: torch.Tensor | None = None, numeric_field_names: Sequence[str] = (),
        position_values: torch.Tensor | None = None, position_mask: torch.Tensor | None = None,
        embedding_token_ids=None, embedding_tokenizer_ids=None, embedding_numeric_values=None, embedding_numeric_ids=None, embedding_scales=None,
    ) -> torch.Tensor:
        """Route CPU or device-resident tokens to the embedding device."""
        if (tuple(tokenizer_names) != tuple(sorted(set(tokenizer_names)))
                or any(name not in self.embeddings for name in tokenizer_names)):
            raise ValueError("Input tokenizer_names must identify distinct configured embedding tables in sorted order")
        if token_ids.ndim != 1 or token_ids.dtype != torch.long:
            raise ValueError("token_ids must be int64 [L]")
        if (tokenizer_ids.shape != token_ids.shape or tokenizer_ids.dtype != torch.long
                or tokenizer_ids.device != token_ids.device):
            raise ValueError("tokenizer_ids must be int64 [L] on the token_ids device")
        if bool(((tokenizer_ids < 0) | (tokenizer_ids >= len(tokenizer_names))).any()):
            raise ValueError("tokenizer_ids must identify an embedding table")
        first = next(self.parameters())
        if (first.device.type == "meta" or any(p.device != first.device for p in self.parameters())
                or (token_ids.device.type != "cpu" and token_ids.device != first.device)):
            raise ValueError("Embedding tables must share the same device with storage, using local or CPU inputs")
        validate_content_tokens(token_ids, numeric_mask)
        validate_embedding_scales(embedding_scales, token_ids, embedding_token_ids, embedding_numeric_ids)
        if (embedding_token_ids is None) != (embedding_tokenizer_ids is None):
            raise ValueError("Embedding token IDs and tokenizer routes must be supplied together")
        if embedding_token_ids is not None:
            if (embedding_tokenizer_ids is None or embedding_token_ids.ndim != 2
                    or embedding_token_ids.shape != embedding_tokenizer_ids.shape
                    or embedding_token_ids.shape[0] != token_ids.numel()
                    or embedding_token_ids.device != token_ids.device
                    or embedding_tokenizer_ids.device != token_ids.device
                    or embedding_token_ids.dtype != torch.long or embedding_tokenizer_ids.dtype != torch.long
                    or bool((embedding_token_ids < -1).any())
                    or bool(((embedding_token_ids == -1) != (embedding_tokenizer_ids == -1)).any())
                    or bool(((embedding_tokenizer_ids < -1) | (embedding_tokenizer_ids >= len(tokenizer_names))).any())):
                raise ValueError("Invalid categorical embedding additions")
        ids, routes = token_ids[:, None], tokenizer_ids[:, None]
        if embedding_token_ids is not None:
            assert embedding_tokenizer_ids is not None
            ids = torch.cat((ids, embedding_token_ids), dim=1)
            routes = torch.cat((routes, embedding_tokenizer_ids), dim=1)
        if (embedding_scales is not None and not embedding_scales.requires_grad
                and embedding_token_ids is not None and embedding_numeric_ids is not None
                and torch.equal(embedding_scales, (embedding_token_ids >= 0) | (embedding_numeric_ids >= 0))):
            embedding_scales = None
        output = self._categorical(ids, routes, tokenizer_names, embedding_scales)
        return self.features(
            output, tokens=token_ids, numeric_values=numeric_values, numeric_mask=numeric_mask,
            numeric_field_ids=numeric_field_ids, numeric_field_names=numeric_field_names,
            position_values=position_values, position_mask=position_mask,
            embedding_numeric_values=embedding_numeric_values, embedding_numeric_ids=embedding_numeric_ids,
            embedding_scales=embedding_scales,
        )

    def _categorical(self, ids: torch.Tensor, routes: torch.Tensor, names: Sequence[str],
                     scales: torch.Tensor | None) -> torch.Tensor:
        """Combine active tables without copying a whole pretrained vocabulary."""
        first = next(self.parameters())
        tables = [self.embeddings[name].embed_tokens.weight for name in names]
        present = ids >= 0
        if not present.any():
            return first.new_zeros((len(ids), self.hidden_dim))
        sizes = ids.new_tensor([len(table) for table in tables])
        if (ids >= sizes[routes]).any():
            raise ValueError("Categorical token ID outside its tokenizer vocabulary")

        # Exclude unused parameters from autograd. Combining small tables
        # reduces dispatches, but copying an entire text vocabulary would
        # dominate a short decode. Gather only the requested rows in that case.
        active = torch.bincount(routes[present], minlength=len(tables)).bool()
        used = active.nonzero().flatten().tolist()
        columns = present.any(dim=0)
        columns[0] = True
        slots = columns.nonzero().flatten().tolist()
        if len(used) == 1:
            weights = tables[used[0]]
            indices = ids[:, slots]
        else:
            sizes[~active] = 0
            large = (sizes > ids.numel()).nonzero().flatten().tolist()
            if large:
                ids = ids.clone()
                for i in large:
                    selected = present & (routes == i)
                    local = ids[selected]
                    tables[i] = tables[i].index_select(0, local.to(first.device, non_blocking=True))
                    sizes[i] = len(local)
                    ids[selected] = torch.arange(len(local), device=ids.device)
            offsets = sizes.cumsum(0) - sizes
            indices = torch.where(present, ids + offsets[routes] + 1, 0)[:, slots]
            weights = torch.cat([first.new_zeros(1, self.hidden_dim), *(tables[i] for i in used)])
        indices = indices.T.contiguous().to(first.device, non_blocking=True)
        result = None
        for column, index in zip(slots, indices.unbind(), strict=True):
            if len(used) == 1:
                values = nn.functional.embedding(index.clamp_min(0), weights)
                values = values.masked_fill((index < 0)[:, None], 0)
            else:
                values = nn.functional.embedding(index, weights)
            if column and scales is not None:
                scale = scales[:, column - 1, None].to(first.device, non_blocking=True)
                values = (values * scale).to(weights.dtype)
            result = values if result is None else result + values
        assert result is not None
        return result
