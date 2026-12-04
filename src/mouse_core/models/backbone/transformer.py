"""Transformer backbone using FlexAttention for every forward.

Llama/Qwen-shaped rotary decoder stacks are supported, including compatible
HuggingFace checkpoints. Other layouts are rejected at construction.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal, cast

import math
import torch
from torch import nn

from mouse_core.models.backbone.base import (
    BaseBackbone,
    _load_transformer_weights,
    _rope_parameters_from_config,
)
from mouse_core.models.backbone.packed_train import _DecoderStack, packed_forward
from mouse_core.models.backbone.llama import _LlamaBackboneConfig, llama_config_kwargs
from mouse_core.models.backbone.qwen3 import _Qwen3BackboneConfig, qwen3_config_kwargs
from mouse_core.models.lora import LoRAConfig

Architecture = Literal["llama", "qwen3", "hf"]


def _as_module(model: _DecoderStack) -> nn.Module:
    """View a decoder stack as ``nn.Module`` for helpers typed that way."""
    return cast(nn.Module, model)

_SOFTMAX_LAYER_TYPES = frozenset({"full_attention", "attention"})
_HYBRID_MODEL_TYPES = frozenset({"qwen3_5", "qwen3_5_text"})


def _cfg_get(cfg: Any, name: str, default: Any = None) -> Any:
    if cfg is None:
        return default
    if isinstance(cfg, dict):
        return cfg.get(name, default)
    return getattr(cfg, name, default)


def _text_cfg(cfg: Any) -> Any:
    text = _cfg_get(cfg, "text_config")
    return text if text is not None else cfg


def grouping_unsupported_reason(cfg: Any) -> str | None:
    """Why this config cannot guarantee ``(sequence_ids, grouping_id)`` isolation.

    Returns ``None`` when the stack is either packed-compatible or a maskable
    softmax decoder. Hybrid / linear / sliding-window / encoder-decoder
    configs return a reason string.
    """
    text = _text_cfg(cfg)
    model_type = str(_cfg_get(cfg, "model_type") or _cfg_get(text, "model_type") or "").lower()
    if model_type in _HYBRID_MODEL_TYPES:
        return f"model_type={model_type!r} is a hybrid linear/full-attention stack"
    if _cfg_get(text, "use_sliding_window", False) or _cfg_get(cfg, "use_sliding_window", False):
        return "sliding-window attention"
    layer_types = _cfg_get(text, "layer_types") or _cfg_get(cfg, "layer_types")
    if layer_types:
        bad = [t for t in layer_types if t not in _SOFTMAX_LAYER_TYPES]
        if bad:
            return f"non-softmax layer types {bad}"
    if _cfg_get(cfg, "is_encoder_decoder", False) or _cfg_get(text, "is_encoder_decoder", False):
        return "encoder-decoder"
    return None


def is_packed_compatible(model: nn.Module) -> bool:
    """True when ``packed_forward`` / ``ContinuousDecodeSession`` can walk this stack."""
    if grouping_unsupported_reason(getattr(model, "config", None)) is not None:
        return False
    if not all(hasattr(model, name) for name in ("layers", "rotary_emb", "norm")):
        return False
    layers = getattr(model, "layers")
    if layers is None or len(layers) < 1:
        return False
    for layer in layers:
        if any(
            not hasattr(layer, name)
            for name in ("input_layernorm", "self_attn", "post_attention_layernorm", "mlp")
        ):
            return False
        attn = layer.self_attn
        if any(not hasattr(attn, name) for name in ("q_proj", "k_proj", "v_proj", "o_proj")):
            return False
        if not hasattr(attn, "scaling"):
            return False
    cfg = getattr(model, "config", None)
    if cfg is None or not hasattr(cfg, "num_attention_heads"):
        return False
    if not hasattr(cfg, "num_key_value_heads"):
        return False
    return True


def _ensure_packed_head_dim(model: nn.Module) -> None:
    cfg = cast(Any, model).config
    if getattr(cfg, "head_dim", None) is None:
        cfg.head_dim = int(cfg.hidden_size) // int(cfg.num_attention_heads)


def _unwrap_decoder(model: nn.Module) -> nn.Module:
    if hasattr(model, "layers") and hasattr(model, "config"):
        return model
    inner = getattr(model, "model", None)
    if inner is not None and hasattr(inner, "layers"):
        return inner
    return model


def _peek_pretrained_config(repo_id_or_path: str | Path, hub_kwargs: dict[str, Any]) -> Any:
    path = Path(repo_id_or_path)
    if path.is_dir() and (path / "config.json").is_file():
        return json.loads((path / "config.json").read_text())
    from transformers import AutoConfig

    return AutoConfig.from_pretrained(repo_id_or_path, **hub_kwargs)


def _hf_config_dict(model: nn.Module) -> dict[str, Any]:
    to_dict = getattr(model.config, "to_dict", None)
    if not callable(to_dict):
        raise TypeError(f"{type(model.config).__name__} has no to_dict(); cannot save architecture='hf'.")
    return json.loads(json.dumps(to_dict(), default=str))


def _build_hf_from_config(hf_config: dict[str, Any]) -> nn.Module:
    from transformers import AutoModel
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING

    model_type = hf_config.get("model_type")
    if not isinstance(model_type, str) or model_type not in CONFIG_MAPPING:
        raise ValueError(
            f"architecture='hf' has unknown model_type={model_type!r}; "
            "cannot rebuild the decoder stack."
        )
    cfg = CONFIG_MAPPING[model_type].from_dict(hf_config)
    return _unwrap_decoder(AutoModel.from_config(cfg))


def _hidden_size(cfg: Any) -> int:
    for name in ("hidden_size", "n_embd", "d_model"):
        value = _cfg_get(cfg, name)
        if value is not None:
            return int(value)
    raise ValueError("HuggingFace config has no hidden_size / n_embd / d_model.")


def _remove_output_norm(model: nn.Module) -> None:
    """Bypass decoder output norms while retaining the HF forward interface."""
    for parent_path in ("", "decoder"):
        parent = model if not parent_path else getattr(model, parent_path, None)
        if not isinstance(parent, nn.Module):
            continue
        for name in ("norm", "ln_f", "final_layer_norm"):
            norm = getattr(parent, name, None)
            if isinstance(norm, nn.Module):
                setattr(parent, name, nn.Identity())


class _IdentityRotaryEmbedding(nn.Module):
    """Position-independent cos=1, sin=0 for every attention execution path."""

    def __init__(self, head_dim: int) -> None:
        super().__init__()
        self.head_dim = head_dim

    def forward(
        self, x: torch.Tensor, position_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        shape = (*position_ids.shape, self.head_dim)
        return x.new_ones(shape), x.new_zeros(shape)


class Backbone(BaseBackbone):
    """Decoder stack using FlexAttention for packed, rectangular, and cached inputs.

    ``dtype`` is required and specifies the dtype of the base weights
    (``torch.float32`` to fine-tune them,
    ``preferred_dtype(device=device)`` for a frozen LoRA base or inference).
    The transformer's final normalization is removed. The backbone returns
    the final decoder layer's residual stream; projection and prediction
    heads own their input normalization.

    Pass **either** ``pretrained=`` **or** ``architecture=``:

    - ``pretrained="Qwen/Qwen3-0.6B"`` inspects the Hub config. A Llama/Qwen3-
      shaped softmax stack uses FlexAttention. Other decoder layouts and
      hybrid / linear / sliding-window stacks raise at construction.
    - ``architecture="qwen3"`` or ``"llama"`` builds that stack from
      ``hidden_dim``, ``num_layers``, ``num_heads``, … (tests, ablations).
    - ``architecture="hf"`` rebuilds a saved generic stack from ``hf_config``.

    Attention is causal within each outer episode, with no distance limit.
    Cached inference retains every token until that episode is reset; its
    shared KV pool budget is independent of training attention semantics.

    CPU forwards require ``torch.no_grad()``; FlexAttention training requires CUDA.

    Token tables and numeric Fourier features belong to an independent
    ``Embedding`` module. This backbone owns only the decoder.

    ``rope_enabled=False`` removes rotary position dependence from supported
    packed stacks in dense, packed, and cached forwards. Causal masking and
    sequence isolation remain active. Set it at construction, before creating
    a cache. The default is ``True``; generic non-packed stacks reject ``False``.
    """

    architecture: Architecture
    uses_packed: bool
    model: _DecoderStack
    _config_kwargs: dict[str, Any]

    def __init__(
        self,
        *,
        dtype: torch.dtype,
        residual_dtype: torch.dtype | None = None,
        autocast_dtype: torch.dtype | None = None,
        hidden_dim: int | None = None,
        pretrained: str | Path | None = None,
        architecture: Architecture | None = None,
        load_weights: bool = True,
        hub_kwargs: dict[str, Any] | None = None,
        lora: LoRAConfig | None = None,
        rope_enabled: bool = True,
        hf_config: dict[str, Any] | None = None,
        **config_kwargs: Any,
    ) -> None:
        super().__init__()
        obsolete = {"train_autocast_dtype", "decode_autocast_dtype"} & config_kwargs.keys()
        if obsolete:
            raise TypeError("Use autocast_dtype for both training and decoding; separate precision settings are not supported")
        if type(rope_enabled) is not bool:
            raise TypeError("rope_enabled must be a boolean.")
        if "use_norm" in config_kwargs:
            raise TypeError(
                "Backbone no longer accepts use_norm; "
                "the final output normalization is always removed."
            )
        if not isinstance(dtype, torch.dtype) or not dtype.is_floating_point:
            raise TypeError(f"dtype must be a floating point torch.dtype, got {dtype!r}.")
        from mouse_core.models.backbone.flex_utils import check_residual_dtype
        self.residual_dtype = check_residual_dtype(residual_dtype, dtype)
        self._set_autocast(autocast_dtype, dtype)
        if pretrained is not None and architecture is not None:
            raise TypeError("Backbone accepts either pretrained= or architecture=, not both.")
        if pretrained is None and architecture is None:
            raise TypeError(
                "Backbone requires pretrained= or architecture= "
                "('llama', 'qwen3', or 'hf')."
            )
        if "num_frequencies" in config_kwargs:
            raise TypeError("num_frequencies is removed; Fourier feature count follows hidden_dim.")
        if "vocab_size" in config_kwargs:
            raise TypeError("Configure vocab_size on Embedding, not Backbone.")

        if pretrained is not None:
            self._init_from_pretrained(
                dtype=dtype,
                hidden_dim=hidden_dim,
                pretrained=pretrained,
                load_weights=load_weights,
                hub_kwargs=hub_kwargs or {},
                lora=lora,
                config_kwargs=config_kwargs,
            )
        else:
            assert architecture is not None
            if config_kwargs:
                # hf rebuild only accepts hf_config; extras are a second path.
                extra = set(config_kwargs)
                if architecture == "hf" and extra:
                    raise TypeError(
                        f"architecture='hf' does not take {sorted(extra)}; "
                        "pass hf_config= from a saved checkpoint."
                    )
            if architecture == "hf":
                if hf_config is None:
                    raise TypeError("architecture='hf' requires hf_config= (from save_model).")
                if hidden_dim is not None and int(hidden_dim) != _hidden_size(hf_config):
                    raise ValueError(
                        f"hidden_dim={hidden_dim} does not match hf_config hidden size "
                        f"{_hidden_size(hf_config)}."
                    )
                self._init_hf_module(
                    model=_build_hf_from_config(hf_config),
                    dtype=dtype,
                    lora=lora,
                )
            else:
                if hidden_dim is None:
                    raise TypeError(
                        f"architecture={architecture!r} requires hidden_dim plus stack "
                        "arguments (e.g. Backbone(architecture='qwen3', "
                        "hidden_dim=128, num_layers=2, num_heads=4))."
                    )
                self._init_named_stack(
                    architecture=architecture,
                    hidden_dim=int(hidden_dim),
                    dtype=dtype,
                    lora=lora,
                    config_kwargs=config_kwargs,
                )
        _remove_output_norm(_as_module(self.model))
        if not rope_enabled:
            if not self.uses_packed:
                raise ValueError("rope_enabled=False requires a packed-compatible rotary decoder.")
            # All execution paths share this module. Identity cos/sin preserve
            # their tensor signatures, including CUDA graph inputs, without
            # evaluating position-dependent frequencies or scaling q/k.
            cast(Any, self.model).rotary_emb = _IdentityRotaryEmbedding(
                int(self.model.config.head_dim)
            )
        self._config_kwargs["rope_enabled"] = rope_enabled

    def enable_kernels(self) -> None:
        """Opt into HF kernels on this existing decoder, without replacing it.

        Call after moving the model to its execution device and before creating
        decode sessions. Packed/cached attention remains FlexAttention; kernels
        can replace supported norm/MLP operations.
        Requires the kernels project extra. HF selects the
        available device/training implementations; speedups need benchmarking.
        """
        cast(Any, self.model).set_use_kernels(True)

    @property
    def rope_enabled(self) -> bool:
        return self._config_kwargs["rope_enabled"]

    def _init_named_stack(
        self,
        *,
        architecture: Literal["llama", "qwen3"],
        hidden_dim: int,
        dtype: torch.dtype,
        lora: LoRAConfig | None,
        config_kwargs: dict[str, Any],
    ) -> None:
        kwargs = dict(config_kwargs)
        if architecture == "llama":
            self.model = _LlamaBackboneConfig(**kwargs).build(
                hidden_dim, vocab_size=1
            )
        else:
            self.model = _Qwen3BackboneConfig(**kwargs).build(
                hidden_dim, vocab_size=1
            )
        self.architecture = architecture
        self.uses_packed = True
        _ensure_packed_head_dim(_as_module(self.model))
        self._config_kwargs = (
            llama_config_kwargs(cast(Any, self.model))
            if architecture == "llama"
            else qwen3_config_kwargs(cast(Any, self.model))
        )
        cast(Any, self.model).set_input_embeddings(None)
        _as_module(self.model).to(dtype)
        self._attach_lora(_as_module(self.model), lora)

    def _init_from_pretrained(
        self,
        *,
        dtype: torch.dtype,
        hidden_dim: int | None,
        pretrained: str | Path,
        load_weights: bool,
        hub_kwargs: dict[str, Any],
        lora: LoRAConfig | None,
        config_kwargs: dict[str, Any],
    ) -> None:
        raw_cfg = _peek_pretrained_config(pretrained, hub_kwargs)
        reason = grouping_unsupported_reason(raw_cfg)
        if reason is not None:
            raise ValueError(
                f"Backbone cannot guarantee grouping isolation for "
                f"{str(pretrained)!r}: {reason}."
            )
        model_type = str(_cfg_get(raw_cfg, "model_type") or "").lower()
        if model_type == "qwen3":
            self._init_named_from_pretrained(
                architecture="qwen3",
                dtype=dtype,
                hidden_dim=hidden_dim,
                pretrained=pretrained,
                load_weights=load_weights,
                hub_kwargs=hub_kwargs,
                lora=lora,
                config_kwargs=config_kwargs,
            )
            return
        if "llama" in model_type:
            self._init_named_from_pretrained(
                architecture="llama",
                dtype=dtype,
                hidden_dim=hidden_dim,
                pretrained=pretrained,
                load_weights=load_weights,
                hub_kwargs=hub_kwargs,
                lora=lora,
                config_kwargs=config_kwargs,
            )
            return
        if config_kwargs:
            raise TypeError(
                f"pretrained overrides {sorted(config_kwargs)} are only supported "
                "for llama/qwen3 packed stacks."
            )
        from transformers import AutoModel

        loaded = _unwrap_decoder(AutoModel.from_pretrained(pretrained, **hub_kwargs))
        reason = grouping_unsupported_reason(getattr(loaded, "config", None))
        if reason is not None:
            raise ValueError(
                f"Backbone cannot guarantee grouping isolation for "
                f"{str(pretrained)!r}: {reason}."
            )
        if hidden_dim is not None and int(hidden_dim) != _hidden_size(loaded.config):
            raise ValueError(
                f"hidden_dim={hidden_dim} does not match pretrained hidden size "
                f"{_hidden_size(loaded.config)} from {str(pretrained)!r}."
            )
        self._init_hf_module(model=loaded, dtype=dtype, lora=lora)

    def _init_named_from_pretrained(
        self,
        *,
        architecture: Literal["llama", "qwen3"],
        dtype: torch.dtype,
        hidden_dim: int | None,
        pretrained: str | Path,
        load_weights: bool,
        hub_kwargs: dict[str, Any],
        lora: LoRAConfig | None,
        config_kwargs: dict[str, Any],
    ) -> None:
        if architecture == "qwen3":
            extracted_kwargs, extracted_hidden_dim, _ = _qwen3_kwargs_from_pretrained(
                repo_id_or_path=pretrained, hub_kwargs=hub_kwargs, overrides=config_kwargs
            )
            model = _Qwen3BackboneConfig(**extracted_kwargs).build(
                extracted_hidden_dim, vocab_size=1
            )
        else:
            extracted_kwargs, extracted_hidden_dim, _ = _llama_kwargs_from_pretrained(
                repo_id_or_path=pretrained, hub_kwargs=hub_kwargs, overrides=config_kwargs
            )
            model = _LlamaBackboneConfig(**extracted_kwargs).build(
                extracted_hidden_dim, vocab_size=1
            )
        if hidden_dim is not None and int(hidden_dim) != extracted_hidden_dim:
            raise ValueError(
                f"hidden_dim={hidden_dim} does not match pretrained hidden size "
                f"{extracted_hidden_dim} from {str(pretrained)!r}."
            )
        self.model = model
        self.architecture = architecture
        self.uses_packed = True
        _ensure_packed_head_dim(_as_module(self.model))
        self._config_kwargs = dict(extracted_kwargs)
        cast(Any, self.model).set_input_embeddings(None)
        if load_weights:
            _load_transformer_weights(
                hub_kwargs=hub_kwargs,
                model=_as_module(self.model),
                repo_id_or_path=pretrained,
            )
        _as_module(self.model).to(dtype)
        self._attach_lora(_as_module(self.model), lora)

    def _init_hf_module(
        self,
        *,
        model: nn.Module,
        dtype: torch.dtype,
        lora: LoRAConfig | None,
    ) -> None:
        packed = is_packed_compatible(model)
        if packed:
            _ensure_packed_head_dim(model)
        elif grouping_unsupported_reason(getattr(model, "config", None)) is not None:
            raise ValueError(
                "Backbone cannot guarantee grouping isolation for "
                f"this stack: {grouping_unsupported_reason(model.config)}."
            )
        else:
            raise ValueError("FlexAttention requires a packed-compatible rotary decoder (Llama/Qwen layout).")
        self.model = cast(_DecoderStack, model)
        self.architecture = "hf"
        self.uses_packed = packed
        self._config_kwargs = {"hf_config": _hf_config_dict(_as_module(self.model))}
        cast(Any, self.model).set_input_embeddings(None)
        _as_module(self.model).to(dtype)
        self._attach_lora(_as_module(self.model), lora)

    @property
    def mlp_intermediate_dim(self) -> int:
        value = vars(self.model.config)["intermediate_size"]
        if type(value) is not int or value < 1:
            raise ValueError("Backbone config intermediate_size must be a positive integer")
        return value

    @property
    def rms_norm_eps(self) -> float:
        value = vars(self.model.config)["rms_norm_eps"]
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError("Backbone config rms_norm_eps must be finite and positive")
        return float(value)

    @property
    def hidden_dim(self) -> int:
        return _hidden_size(self.model.config)

    def _forward_dense(
        self,
        embeds: torch.Tensor,
        *,
        output_hidden_states: bool,
        **kwargs: Any,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        mask = kwargs.pop("attention_mask", None)
        positions = kwargs.pop("position_ids", None)
        if kwargs:
            raise ValueError(f"Unsupported FlexAttention forward arguments: {sorted(kwargs)}")
        batch, length, width = embeds.shape
        valid = torch.ones((batch, length), dtype=torch.bool, device=embeds.device)
        if mask is not None:
            if mask.shape != (batch, length) or not bool(((mask == 0) | (mask == 1)).all()):
                raise ValueError("attention_mask must be a binary [B, T] padding mask")
            valid = mask.to(device=embeds.device, dtype=torch.bool)
        if positions is None:
            positions = torch.arange(length, device=embeds.device).expand(batch, -1)
        elif positions.shape not in ((batch, length), (1, length)):
            raise ValueError("position_ids must have shape [B, T] or [1, T]")
        positions = positions.to(embeds.device).expand(batch, -1)
        groups = torch.arange(batch, device=embeds.device)[:, None].expand(-1, length)
        out = packed_forward(
            model=self.model, embeds=embeds[valid], sequence_ids=groups[valid],
            attention_tiles=self.training_attention_tiles,
            position_ids=positions[valid],
            autocast_dtype=self.autocast_dtype, residual_dtype=self.residual_dtype,
            checkpoint=self.gradient_checkpointing,
            output_hidden_states=output_hidden_states,
        )
        def restore(flat: torch.Tensor) -> torch.Tensor:
            result = flat.new_zeros(batch, length, width)
            result[valid] = flat
            return result
        if isinstance(out, tuple):
            return restore(out[0]), tuple(restore(layer) for layer in out[1])
        return restore(out)


def _qwen3_kwargs_from_pretrained(
    *,
    repo_id_or_path: str | Path,
    hub_kwargs: dict[str, Any],
    overrides: dict[str, Any],
) -> tuple[dict[str, Any], int, int]:
    from transformers import AutoConfig

    hf_cfg = AutoConfig.from_pretrained(repo_id_or_path, **hub_kwargs)
    backbone_kwargs: dict[str, Any] = dict(
        num_layers=hf_cfg.num_hidden_layers,
        num_heads=hf_cfg.num_attention_heads,
        num_key_value_heads=getattr(hf_cfg, "num_key_value_heads", hf_cfg.num_attention_heads),
        head_dim=getattr(hf_cfg, "head_dim", None),
        max_position_embeddings=hf_cfg.max_position_embeddings,
        intermediate_size=hf_cfg.intermediate_size,
        rms_norm_eps=vars(hf_cfg)["rms_norm_eps"],
        attention_bias=getattr(hf_cfg, "attention_bias", False),
    )
    rope_parameters = _rope_parameters_from_config(hf_cfg)
    if rope_parameters is not None:
        backbone_kwargs["rope_parameters"] = rope_parameters
    backbone_kwargs.update(overrides)
    return backbone_kwargs, int(hf_cfg.hidden_size), int(hf_cfg.vocab_size)


def _llama_kwargs_from_pretrained(
    *,
    repo_id_or_path: str | Path,
    hub_kwargs: dict[str, Any],
    overrides: dict[str, Any],
) -> tuple[dict[str, Any], int, int]:
    from transformers import AutoConfig

    hf_cfg = AutoConfig.from_pretrained(repo_id_or_path, **hub_kwargs)
    backbone_kwargs: dict[str, Any] = dict(
        num_layers=hf_cfg.num_hidden_layers,
        num_heads=hf_cfg.num_attention_heads,
        num_key_value_heads=getattr(hf_cfg, "num_key_value_heads", hf_cfg.num_attention_heads),
        max_position_embeddings=hf_cfg.max_position_embeddings,
        intermediate_size=hf_cfg.intermediate_size,
        rms_norm_eps=vars(hf_cfg)["rms_norm_eps"],
        attention_bias=getattr(hf_cfg, "attention_bias", False),
    )
    rope_parameters = _rope_parameters_from_config(hf_cfg)
    if rope_parameters is not None:
        backbone_kwargs["rope_parameters"] = rope_parameters
    backbone_kwargs.update(overrides)
    return backbone_kwargs, int(hf_cfg.hidden_size), int(hf_cfg.vocab_size)
