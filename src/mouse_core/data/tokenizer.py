"""Tokenizer — independent events → token arrays → marked StepTokens.

I/O
---
* ``tokenizer(event)`` emits token arrays from one descriptor/payload event.
* ``tokenizer.encode(events)`` assembles complete steps by their markers.

All fields emit into one token-ID stream, with ``tokenizer_ids`` selecting
the embedding table for each token. Fields with ``numeric_field`` also emit a
scaled scalar in ``numeric_values`` and set ``numeric_mask=True``. Fields without
a present numeric addition set the mask to false. Pack ragged event sequences
with :meth:`Tokenizer.pack_rows`; pack already-tokenized steps with
:func:`~mouse_core.data.token_batch.pack_token_batch`.
:func:`save_tokenizer` writes the packing spec as ``tokenizer.json``;
:func:`load_tokenizer` is the one recall path. Hub upload saves it alongside
the model via :func:`~mouse_core.models.io.push_model_to_hub`.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from tensordict import TensorDict

from mouse_core.data.events import INDEX_FIELDS, EventLog
from mouse_core.data.io_fields import coerce_io_fields
from mouse_core.data.modality import (
    KIND_IMAGE,
    KIND_NUMERIC,
    KIND_TEXT,
    KIND_TOKEN,
    EmbeddingComponentSpec, TokenizerModalitySpec,
    _field_label,
    copy_keep_fields,
    render_text_format,
    resolve_tokenizer_modalities,
    unwrap_scalar,
)
from mouse_core.data.step_sampling import _StepBoundary
from mouse_core.data.token_batch import StepTokens, pack_token_batch


def _objective_config(objective_fields):
    pairs = coerce_io_fields(
        objective_fields or (),
        who="tokenizer objective_fields",
        allow_empty=True,
    )
    missing_values = {}
    for spec, (_, output_name) in zip(objective_fields or (), pairs):
        if "missing_value" in spec:
            value = spec["missing_value"]
            if value is None:
                if output_name != "action":
                    raise ValueError("Only action labels may use missing_value=None")
            elif isinstance(value, list) and not value:
                value = []
            elif not isinstance(value, (bool, int, float)) or not math.isfinite(value):
                raise ValueError("objective missing_value must be a finite numeric scalar or an empty list")
            missing_values[output_name] = value
    return pairs, missing_values


def _register_special_tokens(tokenizer, specs):
    tokens = list(dict.fromkeys(render_text_format(spec, payload={}) for spec in specs if spec.special))
    if tokens:
        tokenizer.add_tokens(tokens, special_tokens=True)
    result = {}
    for token in tokens:
        ids = _tokenize_ids(tokenizer, token)
        if len(ids) != 1:
            raise ValueError(f"Special token {token!r} must encode to exactly one ID")
        result[token] = ids[0]
    return result


class Tokenizer:
    """Encode each event using an ordered field list, then assemble marked steps.

    ``tokenizer(event)`` returns an event's token arrays, possibly empty. It does
    not impose a descriptor schema. Omitted ``descriptors`` match every event;
    a mapping filters events by matching all supplied descriptor keys. ``input_field`` optionally filters
    payload names (one name or a list); formats use those names directly. ``head_output="all"`` marks
    exactly the tokens that field emits, including optional special tokens.
    Matching fields emit in ``input_fields`` order, regardless of payload key
    order. Each field is tokenized separately; text never merges across fields
    or events, and earlier events never supply missing input values.
    No readout is appended implicitly. ``encode(events)`` groups
    those arrays using ``step_field`` and returns completed ``StepTokens`` for
    a finalized sample. Pass ``transform=tokenizer.encode`` to a data loader.
    All encoding entry points accept ``context=`` and forward it to format
    callbacks declaring ``*, context``. It is never merged into event payloads.
    Without a supplied context, these callbacks receive ``None``.

    The required ``tokenizers={name: pretrained_name_or_callable}`` dictionary
    defines the backends, even when there is only one. It includes image
    backends as callables returning discrete IDs. Set ``tokenizer=name``
    on each input field. A lone backend or one named
    ``default`` is used for fields without a selector. IDs stay local to each
    backend; ``tokenizer_names[tokenizer_ids[i]]`` identifies token i's table.
    Dictionary names are sorted so insertion order cannot change routing.
    Numeric inputs emit token_id=-1 for a Fourier-only position, with no
    categorical base lookup. Their field identity is an explicit addition.

    Standard fast Hugging Face backends encode each field directly in Rust,
    without computing unused offsets or Python output dictionaries. HF owns
    any internal tokenization cache; this class retains no text-to-ID cache.
    Custom backends and HF encoding overrides keep their callable behavior.

    A changed marker starts a step before that event. Missing markers continue
    the current step; the first event requires a marker. ``episode_field``
    separates repeated step indices in different episodes. Use ``stream()``
    for chunks that can end mid-step, and explicitly flush a completed tail.

    Objective fields select payload fields or envelope metadata. A qualified
    name such as ``action.action`` selects one role's payload. Repeated
    labels use the last value in the step. Missing defaults apply only when
    the complete step has no value. No labels or metadata are implicit inputs.
    """

    def __init__(self, *, tokenizers: Mapping[str, Any], input_fields, step_field="step_index",
                 episode_field="episode_index", objective_fields=None, hub_kwargs=None, numeric_encoders=None):
        if not isinstance(tokenizers, Mapping) or not tokenizers:
            raise TypeError("tokenizers must be a nonempty dictionary of names to backends")
        if any(not isinstance(name, str) or not name for name in tokenizers):
            raise ValueError("tokenizer names must be nonempty strings")
        _StepBoundary(step_field, episode_field)
        self.step_field = step_field
        self.episode_field = episode_field
        self.objective_fields, self.objective_missing_values = _objective_config(objective_fields)
        self.numeric_encoders = deepcopy(dict(numeric_encoders or {}))
        for name, bounds in self.numeric_encoders.items():
            if not isinstance(name, str) or not name or not isinstance(bounds, Mapping) or set(bounds) != {"min", "max"}:
                raise ValueError("numeric_encoders must map names to explicit min/max bounds")
            low, high = bounds["min"], bounds["max"]
            if (type(low) not in (int, float) or type(high) not in (int, float)
                    or not math.isfinite(low) or not math.isfinite(high) or not low < high
                    or not math.isfinite(high-low)):
                raise ValueError("Numeric encoders require finite increasing physical bounds")
        self.input_fields = tuple(field if isinstance(field, TokenizerModalitySpec) else TokenizerModalitySpec(**field)
                                  for field in input_fields)
        _, meta = resolve_tokenizer_modalities(self.input_fields)
        self._meta = tuple(enumerate(meta))
        self._descriptor_keys = tuple(sorted({key for spec in self.input_fields
                                              for key in (spec.descriptors or {})}))
        self._descriptor_meta = {}
        sources = dict(tokenizers)
        self.tokenizer_names = tuple(sorted(sources))
        default = "default" if "default" in sources else self.tokenizer_names[0] if len(sources) == 1 else None
        field_tokenizers = []
        for spec in self.input_fields:
            # Numeric positions have no categorical content lookup. Their route
            # is a placeholder; explicit additions retain their own routes.
            name = self.tokenizer_names[0] if spec.type == KIND_NUMERIC else spec.tokenizer or default
            if name not in sources:
                raise ValueError(f"Input field {_field_label(spec)!r} must select a configured tokenizer; got {name!r}")
            field_tokenizers.append(name)
        from mouse_core.data.vocabulary import VocabularyTokenizer
        sources = {name: VocabularyTokenizer(value["tokens"])
                   if isinstance(value, dict) and set(value) == {"type", "tokens"} and value["type"] == "vocabulary"
                   else value for name, value in sources.items()}
        self.tokenizer_sources = {name: value.config() if isinstance(value, VocabularyTokenizer)
                                  else str(value) if isinstance(value, (str, Path)) else None
                                  for name, value in sources.items()}
        self.tokenizers: dict[str, Any] = {}
        for name, source in sources.items():
            if isinstance(source, (str, Path)):
                from transformers import AutoTokenizer
                source = AutoTokenizer.from_pretrained(str(source), **dict(hub_kwargs or {}))
            if not callable(source):
                raise TypeError(f"Tokenizer {name!r} must be a callable backend or pretrained identifier")
            self.tokenizers[name] = source
        # Identity belongs to the source input field, not its value or token ID.
        field_keys = [("encoder:" + spec.numeric_encoder if spec.numeric_encoder else json.dumps([spec.descriptors, spec.numeric_field], separators=(",", ":")))
                      if spec.numeric_field is not None else None for spec in self.input_fields]
        self.numeric_field_names = tuple(dict.fromkeys(key for key in field_keys if key is not None))
        self.numeric_field_names = tuple(dict.fromkeys((*self.numeric_field_names, *("encoder:" + name for name in self.numeric_encoders))))
        self._numeric_routes = tuple(-1 if key is None else self.numeric_field_names.index(key)
                                     for key in field_keys)
        self._backends = tuple(self.tokenizers[name] for name in field_tokenizers)
        self._routes = tuple(self.tokenizer_names.index(name) for name in field_tokenizers)
        self.special_token_ids = {}
        for name in self.tokenizer_names:
            specs = [spec for spec, selected in zip(self.input_fields, field_tokenizers) if selected == name]
            ids = _register_special_tokens(self.tokenizers[name], specs)
            if ids:
                self.special_token_ids[name] = ids
        encoders = {name: _TextEncoder(backend) for name, backend in self.tokenizers.items()}
        self._text_encoders = tuple(encoders[name] for name in field_tokenizers)
        self._addition_width = max((len(spec.embeddings) for spec in self.input_fields), default=0)
        self._addition_encoders = encoders
        for spec in self.input_fields:
            if spec.numeric_encoder is not None:
                limits = self.numeric_encoders.get(spec.numeric_encoder)
                if limits != {"min": spec.fourier_min, "max": spec.fourier_max}:
                    raise ValueError("Field numeric bounds must match its selected encoder")
            for component in cast(tuple[EmbeddingComponentSpec, ...], spec.embeddings):
                if component.type == "token" and component.tokenizer not in sources:
                    raise ValueError(f"Unknown embedding tokenizer {component.tokenizer!r}")
                if component.type == "numeric" and component.encoder not in self.numeric_encoders:
                    raise ValueError(f"Unknown numeric encoder {component.encoder!r}")

    def __call__(self, event: Mapping, *, context=None) -> dict[str, np.ndarray]:
        """Encode matching fields from one decoded event, without adding a step."""
        if not isinstance(event, Mapping) or not {'descriptors', "payload"} <= event.keys():
            raise TypeError("Tokenizer expects a descriptor/payload event")
        descriptors = event["descriptors"]
        if not isinstance(descriptors, Mapping):
            raise ValueError("Event descriptors must be a JSON object")
        # Only filtering keys affect routing; timestamps do not grow this cache.
        key = json.dumps({k: descriptors[k] for k in self._descriptor_keys if k in descriptors},
                         sort_keys=True, separators=(",", ":"), allow_nan=False)
        meta = self._descriptor_meta.get(key)
        if meta is None:
            meta = tuple((i, item) for i, item in self._meta
                         if all(k in descriptors and descriptors[k] == v
                                for k, v in (item.spec.descriptors or {}).items()))
            if len(self._descriptor_meta) >= 1024:
                self._descriptor_meta.clear()
            self._descriptor_meta[key] = meta
        payload = event["payload"]
        if meta and not isinstance(payload, Mapping):
            raise TypeError("Configured event input fields require an object payload")
        values = _tokenize_fields(row=payload, descriptors=descriptors, meta=meta, tokenizers=self._backends,
                                  tokenizer_routes=self._routes, numeric_routes=self._numeric_routes, text_encoders=self._text_encoders, additions=self, context=context)
        return values

    def stream(self, *, include_objectives: bool = True, context=None) -> EventTokenStream:
        return EventTokenStream(self, include_objectives=include_objectives, context=context)

    def encode(self, events, *, include_objectives: bool = True, context=None) -> list[StepTokens]:
        """Encode a finalized sample of raw events or persisted JSON payloads.

        The sample must contain complete steps. Unlike ``stream.push``, this
        method flushes the final step at the end of the supplied sequence.
        """
        stream = self.stream(include_objectives=include_objectives, context=context)
        steps = []
        for event in events:
            completed = stream.push(event, encoded_payload=not isinstance(events, EventLog))
            if completed is not None:
                steps.append(completed)
        last = stream.flush()
        if last is not None:
            steps.append(last)
        return steps

    def pack_rows(self, *, rows, context=None) -> tuple[TensorDict, TensorDict]:
        """Return model inputs and objective step mappings for inference, without labels."""
        steps, sids = [], []
        for index, events in enumerate(rows):
            encoded = self.encode(events, include_objectives=False, context=context)
            steps.extend(encoded)
            sids.extend([index] * len(encoded))
        inputs, objective_data = pack_token_batch(steps=steps, sequence_ids=sids if steps else None,
                                        batch_size=len(rows))
        if not steps:
            inputs.set_non_tensor("tokenizer_names", self.tokenizer_names)
            inputs.set_non_tensor("numeric_field_names", self.numeric_field_names)
            for name in ("embedding_token_ids", "embedding_tokenizer_ids", "embedding_numeric_values", "embedding_numeric_ids", "embedding_scales"):
                inputs[name] = torch.empty((0, self._addition_width), dtype=inputs[name].dtype)
        return inputs, objective_data


class EventTokenStream:
    """Per-sequence token accumulator. Each push tokenizes exactly one event.

    A new marker returns the preceding step. ``flush()`` explicitly completes
    the current step; merely ending an input chunk does not. Create a separate
    stream per sequence; the Tokenizer itself has no mutable stream state.
    """

    def __init__(self, tokenizer: Tokenizer, *, include_objectives: bool = True, context=None):
        self.tokenizer = tokenizer
        self.context = context
        self.include_objectives = include_objectives
        self._boundary = _StepBoundary(tokenizer.step_field, tokenizer.episode_field)
        self._pieces: list[dict[str, np.ndarray]] = []
        self._labels: dict[str, Any] = {}

    def push(self, event: Mapping, *, encoded_payload: bool = False) -> StepTokens | None:
        if not isinstance(event, Mapping) or not {'descriptors', "payload"} <= event.keys():
            raise TypeError("Tokenizer expects a descriptor/payload event")
        event = {key: value for key, value in event.items()
                 if key not in INDEX_FIELDS or value is not None}
        if encoded_payload:
            event = {**event, **{k: json.loads(event[k]) for k in ("descriptors", "payload")
                               if isinstance(event[k], str)}}
        piece = self.tokenizer(event, context=self.context)
        boundary = replace(self._boundary)
        changed = boundary.advance(event)
        if not changed and not self._pieces:
            raise ValueError("Cannot append events to a flushed step; start a new step marker")
        completed = self._finish() if changed and self._pieces else None
        labels = {} if changed else dict(self._labels)
        if self.include_objectives:
            payload = event["payload"]
            for name, _ in self.tokenizer.objective_fields:
                role, separator, field = name.partition(".")
                if separator and role == event["descriptors"].get("role") and isinstance(payload, Mapping):
                    if field in payload:
                        labels[name] = deepcopy(payload[field])
                elif not separator:
                    if name in event and isinstance(payload, Mapping) and name in payload:
                        raise ValueError(f"Event envelope and payload both supply objective field {name!r}")
                    if isinstance(payload, Mapping) and name in payload:
                        labels[name] = deepcopy(payload[name])
                    elif name in event:
                        labels[name] = deepcopy(event[name])
        if changed:
            self._pieces = []
        self._boundary = boundary
        self._labels = labels
        self._pieces.append(piece)
        return completed

    def _finish(self) -> StepTokens:
        pieces = self._pieces
        values = {name: np.concatenate([piece[name] for piece in pieces]) for name in
                  ("token_ids", "numeric_values", "numeric_mask", "head_mask", "field_start_mask", "field_end_mask", "tokenizer_ids", "position_values", "position_mask", "numeric_field_ids", "embedding_token_ids", "embedding_tokenizer_ids", "embedding_numeric_values", "embedding_numeric_ids", "embedding_scales")}
        objective = copy_keep_fields(self._labels,
                                    self.tokenizer.objective_fields if self.include_objectives else (),
                                    missing_values=self.tokenizer.objective_missing_values)
        return StepTokens(**values, objective_fields=objective, tokenizer_names=self.tokenizer.tokenizer_names,
                          numeric_field_names=self.tokenizer.numeric_field_names)

    def flush(self) -> StepTokens | None:
        if not self._pieces:
            return None
        completed = self._finish()
        self._pieces = []
        self._labels = {}
        return completed


def _selected_payload(spec: TokenizerModalitySpec, row: Mapping[str, Any]) -> dict[str, Any] | None:
    if spec.input_field is None:
        return {name: unwrap_scalar(value) for name, value in row.items()}
    payload = {name: unwrap_scalar(row.get(name)) for name in spec.input_names}
    if all(value is None for value in payload.values()):
        return None
    if spec.input_index is not None:
        name = spec.input_names[0]
        payload[name] = _text_scalar(spec, payload[name])
    return payload


def _field_text_value(spec: TokenizerModalitySpec, row: Mapping[str, Any], *, context=None) -> str | None:
    payload = _selected_payload(spec, row)
    if payload is None:
        return None
    if callable(spec.format):
        payload = {**row, **payload}
        text = spec.format(payload, context=context) if spec._format_context else spec.format(payload)
        if not isinstance(text, str):
            raise TypeError("A text format callback must return a string")
        return text
    return render_text_format(spec, payload=payload)


def _numeric_scaled(spec: TokenizerModalitySpec, row: dict[str, Any]) -> float | None:
    """Map the field's number from ``[fourier_min, fourier_max]`` onto ``[-1, 1]``."""
    in_name = spec.numeric_field
    if not in_name:
        return None
    raw = row.get(in_name)
    if raw is None:
        return None
    scalar = _select_scalar(raw, who=in_name, index=spec.numeric_index, index_name="numeric_index")
    who = in_name
    if isinstance(scalar, (bool, np.bool_)):
        raise TypeError(
            f"numeric field {who!r} value must be a real number, "
            f"got {type(scalar).__name__}"
        )
    if not isinstance(scalar, (int, float, np.integer, np.floating)):
        raise TypeError(
            f"numeric field {who!r} value must be a real number, "
            f"got {type(scalar).__name__}"
        )
    value = float(scalar)
    if not math.isfinite(value):
        raise ValueError(f"numeric field {who!r} value must be finite, got {value!r}")
    lo = spec.fourier_min
    hi = spec.fourier_max
    if lo is None or hi is None:
        raise RuntimeError(f"numeric field {who!r} is missing fourier bounds")
    scaled = 2.0 * ((value - lo) / (hi - lo)) - 1.0
    if not math.isfinite(scaled) or abs(scaled) > np.finfo(np.float32).max:
        raise ValueError("Scaled numeric value must be finite in float32")
    return scaled


def _text_scalar(spec: TokenizerModalitySpec, raw: Any) -> Any:
    """Scalar to interpolate, or one element selected by ``input_index``."""
    return _select_scalar(raw, who=_field_label(spec), index=spec.input_index, index_name="input_index")


def _select_scalar(raw: Any, *, who: str, index: int | None, index_name: str) -> Any:
    rank = _value_rank(raw)
    if index is None:
        if rank == 1:
            raise ValueError(
                f"field {who!r} value is a 1-D vector; set {index_name}= "
                "to select an element"
            )
        if rank is not None and rank != 0:
            raise ValueError(
                f"field {who!r} value has rank {rank}; expected a scalar"
            )
        return unwrap_scalar(raw)
    if rank is None or rank == 0:
        raise ValueError(
            f"field {who!r} {index_name}={index} requires a 1-D vector, "
            "got a scalar"
        )
    if rank != 1:
        raise ValueError(
            f"field {who!r} {index_name}={index} requires a 1-D vector, "
            f"got rank {rank}"
        )
    n = _vector_length(raw)
    if index >= n:
        raise ValueError(
            f"field {who!r} {index_name}={index} is out of range for a "
            f"vector of length {n}"
        )
    return unwrap_scalar(_vector_at(raw, index))


def _value_rank(value: Any) -> int | None:
    """Array rank, or ``None`` when ``value`` is a scalar (including ``str``)."""
    if isinstance(value, (str, bytes)):
        return None
    if isinstance(value, torch.Tensor):
        return int(value.ndim)
    if isinstance(value, np.ndarray):
        return int(value.ndim)
    if isinstance(value, (list, tuple)):
        if len(value) == 0:
            return 1
        if any(_is_nested_element(item) for item in value):
            return 2
        return 1
    return None


def _is_nested_element(item: Any) -> bool:
    if isinstance(item, (str, bytes)):
        return False
    if isinstance(item, (list, tuple, np.ndarray)):
        return True
    if isinstance(item, torch.Tensor):
        return item.ndim >= 1
    return False


def _vector_length(value: Any) -> int:
    if isinstance(value, (torch.Tensor, np.ndarray)):
        return int(value.shape[0])
    return len(value)


def _vector_at(value: Any, index: int) -> Any:
    return value[index]


def _require_one_token(spec: TokenizerModalitySpec, token_ids: list[int]) -> None:
    """``token`` formats tokenize to one id."""
    n = len(token_ids)
    if n == 1:
        return
    who = _field_label(spec) if spec.input_field is not None else spec.type
    raise ValueError(
        f"{spec.type} field {who!r} format={spec.format!r} tokenized to "
        f"{n} tokens; expected 1"
    )


def _require_max_tokens(spec: TokenizerModalitySpec, token_ids: list[int]) -> None:
    limit = spec.max_tokens
    if limit is None:
        return
    n = len(token_ids)
    if n > limit:
        raise ValueError(
            f"field {spec.input_field or 'const'!r} tokenized to {n} tokens "
            f"(max_tokens={limit})"
        )


def _tokenize_ids(tokenizer: Any, text: str) -> list[int]:
    if not text:
        return []
    encoded = tokenizer(text, add_special_tokens=False)
    ids = encoded["input_ids"]
    if isinstance(ids, torch.Tensor):
        ids = ids.view(-1).tolist()
    elif ids and isinstance(ids[0], (list, tuple)):
        ids = ids[0]
    out: list[int] = []
    for i in ids:
        if isinstance(i, torch.Tensor):
            out.append(int(i.item()))
        else:
            out.append(int(i))
    return out


class _TextEncoder:
    """Encode one field at a time; leave caching to the native HF backend."""

    def __init__(self, backend: Any):
        from transformers import PreTrainedTokenizerFast

        self.backend = backend
        self._native = (
            isinstance(backend, PreTrainedTokenizerFast)
            and not hasattr(backend, "_switch_to_input_mode")
            and all(getattr(getattr(backend, name), "__func__", None)
                    is getattr(PreTrainedTokenizerFast, name) for name in (
                        "__call__", "_encode_plus", "_convert_encoding",
                        "_get_padding_truncation_strategies", "set_truncation_and_padding",
                    ))
        )

    def __call__(self, text: str) -> list[int]:
        if not text:
            return []
        if self._native:
            native = self.backend.backend_tokenizer
            # The HF wrapper resets these settings before encoding. Use it
            # when needed rather than changing a shared backend ourselves.
            if (native.padding is None and native.truncation is None
                    and native.encode_special_tokens == self.backend.split_special_tokens):
                # Singleton input: fields never merge or execute out of order.
                # Offsets are unused; only take the independent field's IDs.
                return native.encode_batch_fast([text], add_special_tokens=False)[0].ids
        return _tokenize_ids(self.backend, text)


def _image_token_ids(image_tokenizer: Any, value: Any, *, in_name: str) -> list[int]:
    if image_tokenizer is None:
        raise RuntimeError("image_tokenizer is not configured")
    out = image_tokenizer(value)
    if isinstance(out, torch.Tensor):
        if out.ndim == 2 and out.shape[-1] > 1:
            raise TypeError("image_tokenizer must return token ids, not embeddings")
        img_ids = [int(x) for x in out.view(-1).tolist()]
    elif isinstance(out, (list, tuple, np.ndarray)):
        img_ids = [int(x) for x in np.asarray(out).ravel().tolist()]
    else:
        raise TypeError("image_tokenizer must return a sequence of token ids")
    if not img_ids:
        raise ValueError(f"image tokenizer returned no tokens for {in_name!r}")
    return img_ids


def _tokenize_fields(*, row, descriptors, meta, tokenizers, tokenizer_routes, numeric_routes, text_encoders, additions, context=None):
    token_ids: list[int] = []
    tokenizer_ids: list[int] = []
    numeric_values: list[float] = []
    numeric_mask: list[bool] = []
    head_mask: list[bool] = []
    field_start_mask: list[bool] = []
    field_end_mask: list[bool] = []
    numeric_field_ids: list[int] = []
    position_values: list[float] = []
    position_mask: list[bool] = []
    component_tokens, component_tables, component_values, component_numeric, component_scales = [], [], [], [], []

    def _emit(
        emitted_ids: list[int], *, spec: TokenizerModalitySpec, field_id: int,
        head_output: str = "none",
    ) -> None:
        _require_max_tokens(spec, emitted_ids)
        position = descriptors.get(spec.position_field) if spec.position_field is not None else None
        if position is not None:
            position = unwrap_scalar(position)
            if isinstance(position, bool) or not isinstance(position, (int, float)) or not math.isfinite(position):
                raise ValueError("position_field must contain a finite numeric scalar")
            # Modality construction has already validated these bounds.
            low, high = cast(float, spec.position_fourier_min), cast(float, spec.position_fourier_max)
            position = 2.0 * ((float(position) - low) / (high - low)) - 1.0
            if not math.isfinite(position):
                raise ValueError("Scaled position must be finite")
        numeric_value = _numeric_scaled(spec, row)
        is_numeric = numeric_value is not None
        ids, tables, numbers, routes = ([-1] * additions._addition_width, [-1] * additions._addition_width,
                                         [0.] * additions._addition_width, [-1] * additions._addition_width)
        scales = [0.] * additions._addition_width
        for j, component in enumerate(cast(tuple[EmbeddingComponentSpec, ...], spec.embeddings)):
            value: Any = None
            if component.source is not None:
                value = {"descriptors": descriptors, "payload": row}
                try:
                    for key in component.source:
                        value = value[key]
                except (KeyError, IndexError, TypeError):
                    if component.optional:
                        continue
                    raise ValueError(f"Missing embedding source {component.source}") from None
                if value is None:
                    if component.optional:
                        continue
                    raise ValueError(f"Null embedding source {component.source}")
            scales[j] = component.scale
            if component.type == "token":
                assert component.format is not None and component.tokenizer is not None
                rendered = component.format.format(value=value)
                encoded = additions._addition_encoders[component.tokenizer](rendered)
                if len(encoded) != 1:
                    raise ValueError("Embedding additions must produce exactly one token")
                backend = additions.tokenizers[component.tokenizer]
                if getattr(backend, "unk_token_id", None) == encoded[0]:
                    raise ValueError(f"Unknown categorical embedding value: {rendered!r}")
                ids[j], tables[j] = encoded[0], additions.tokenizer_names.index(component.tokenizer)
            else:
                value = unwrap_scalar(value)
                assert component.encoder is not None
                limits = additions.numeric_encoders[component.encoder]
                if (type(value) not in (int, float) or not math.isfinite(value)
                        or not limits["min"] <= value < limits["max"]):
                    raise ValueError(f"Embedding value outside physical bounds for {component.encoder}")
                numbers[j] = 2 * ((value - limits["min"]) / (limits["max"] - limits["min"])) - 1
                routes[j] = additions.numeric_field_names.index("encoder:" + component.encoder)
        for target, vector in ((component_tokens, ids), (component_tables, tables),
                               (component_values, numbers), (component_numeric, routes),
                               (component_scales, scales)):
            target.extend([vector] * len(emitted_ids))
        token_ids.extend(emitted_ids)
        tokenizer_ids.extend([tokenizer_routes[field_id]] * len(emitted_ids))
        numeric_values.extend([0.0 if numeric_value is None else numeric_value] * len(emitted_ids))
        numeric_mask.extend([is_numeric] * len(emitted_ids))
        numeric_field_ids.extend([numeric_routes[field_id] if is_numeric else -1] * len(emitted_ids))
        position_values.extend([0.0 if position is None else position] * len(emitted_ids))
        position_mask.extend([position is not None] * len(emitted_ids))
        selected = [head_output == "all"] * len(emitted_ids)
        if selected and head_output == "last":
            selected[-1] = True
        head_mask.extend(selected)
        field_start_mask.extend([i == 0 for i in range(len(emitted_ids))])
        field_end_mask.extend([i == len(emitted_ids) - 1 for i in range(len(emitted_ids))])

    for field_id, m in meta:
        spec = m.spec
        tokenizer = tokenizers[field_id]
        text_ids = text_encoders[field_id]
        if m.kind == KIND_NUMERIC:
            if _numeric_scaled(spec, row) is not None:
                _emit([-1], spec=spec, field_id=field_id, head_output=spec.head_output)
            continue
        if m.kind in (KIND_TEXT, KIND_TOKEN):
            rendered = _field_text_value(spec, row, context=context)
            if rendered is None or rendered == "":
                continue
            if tokenizer is None:
                raise RuntimeError("tokenizer required to tokenize text runs")
            emitted_ids = text_ids(rendered)
            if m.kind == KIND_TOKEN:
                _require_one_token(spec, emitted_ids)
            _emit(
                emitted_ids,
                spec=spec, field_id=field_id,
                head_output=spec.head_output,
            )
            continue

        if m.kind != KIND_IMAGE:
            raise ValueError(f"unsupported modality kind {m.kind!r}")
        for in_name in spec.input_names if spec.input_field is not None else row:
            value = row.get(in_name)
            if value is None:
                continue
            img_ids = _image_token_ids(tokenizer, value, in_name=in_name)
            _emit(img_ids, spec=spec, field_id=field_id, head_output=spec.head_output)

    size = (len(token_ids), additions._addition_width)
    return dict(
        embedding_token_ids=np.asarray(component_tokens, dtype=np.int64).reshape(size),
        embedding_tokenizer_ids=np.asarray(component_tables, dtype=np.int64).reshape(size),
        embedding_numeric_values=np.asarray(component_values, dtype=np.float64).reshape(size),
        embedding_numeric_ids=np.asarray(component_numeric, dtype=np.int64).reshape(size),
        embedding_scales=np.asarray(component_scales, dtype=np.float32).reshape(size),
        token_ids=np.asarray(token_ids, dtype=np.int64),
        tokenizer_ids=np.asarray(tokenizer_ids, dtype=np.int64),
        numeric_values=np.asarray(numeric_values, dtype=np.float32),
        numeric_mask=np.asarray(numeric_mask, dtype=bool),
        numeric_field_ids=np.asarray(numeric_field_ids, dtype=np.int64),
        position_values=np.asarray(position_values, dtype=np.float64),
        position_mask=np.asarray(position_mask, dtype=bool),
        head_mask=np.asarray(head_mask, dtype=bool),
        field_start_mask=np.asarray(field_start_mask, dtype=bool),
        field_end_mask=np.asarray(field_end_mask, dtype=bool),
    )


TOKENIZER_FORMAT = "mouse-core-tokenizer-v9"
TOKENIZER_FILENAME = "tokenizer.json"


def _jsonable(value: Any) -> Any:
    """JSON-safe form of a tokenizer field value."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, tuple):
        return [_jsonable(v) for v in value]
    if isinstance(value, list):
        return [_jsonable(v) for v in value]
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    return value


def _jsonable_callback(callback: Any) -> str:
    """Serialize a tokenizer callback as ``module:qualname``."""
    from mouse_core.data.callbacks import callable_ref

    return callable_ref(callback)


def _input_fields_config(specs):
    input_fields: list[dict[str, Any]] = []
    for spec in specs:
        data = asdict(spec)
        field: dict[str, Any] = {}
        for key, value in data.items():
            if key.startswith("_") or value is None:
                continue
            if key in ("special",) and value is False:
                continue
            if key == "format_functions":
                if value:
                    field[key] = {name: _jsonable_callback(fn) for name, fn in value.items()}
                continue
            if key == "format" and callable(value):
                field[key] = {"callable": _jsonable_callback(value)}
                continue
            field[key] = _jsonable(value)
        input_fields.append(field)
    return input_fields


def tokenizer_config(*, tokenizer: Tokenizer) -> dict[str, Any]:
    """Public tokenization specification, including event payload schemas."""
    objective_fields: list[dict[str, Any]] = []
    for in_name, out_name in tokenizer.objective_fields:
        entry: dict[str, Any] = {"input_field": in_name}
        if out_name != in_name:
            entry["output_field"] = out_name
        if out_name in tokenizer.objective_missing_values:
            entry["missing_value"] = tokenizer.objective_missing_values[out_name]
        objective_fields.append(entry)
    result = {
        "format": TOKENIZER_FORMAT,
        "tokenizers": {name: tokenizer.tokenizer_sources[name] for name in tokenizer.tokenizer_names},
        "objective_fields": objective_fields,
        "numeric_encoders": tokenizer.numeric_encoders,
    }

    result["step_field"] = tokenizer.step_field
    result["episode_field"] = tokenizer.episode_field
    result["input_fields"] = _input_fields_config(tokenizer.input_fields)
    if tokenizer.special_token_ids:
        result["special_token_ids"] = tokenizer.special_token_ids
    return result


def save_tokenizer(*, tokenizer: Tokenizer, path: str | Path) -> None:
    """Write ``tokenizer.json`` into *path*, which may also contain model weights."""
    config = tokenizer_config(tokenizer=tokenizer)
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    with (path / TOKENIZER_FILENAME).open("w") as fh:
        json.dump(config, fh, indent=2)
        fh.write("\n")


def load_tokenizer(
    *,
    repo_id_or_path: str,
    tokenizers=None,
    force_download: bool = True,
    local_dir: str | Path | None = None,
    **kwargs: Any,
) -> Tokenizer:
    """Load a tokenizer packing spec from a checkpoint directory or Hub repo.

    The JSON is the packing contract (fields, format callback refs,
    ``objective_fields``, and the named ``tokenizers`` dictionary).
    Pretrained backends reload from saved identifiers. Supply custom text
    or image backends by name in ``tokenizers=``.

    Args:
        repo_id_or_path: Local tokenizer directory or Hub repo id from
            :func:`save_tokenizer` / ``push_model_to_hub(..., repo_id=)``.
        tokenizers: Optional dictionary overriding named backends. Custom
            callables must be supplied again by name; other entries reload
            from saved pretrained identifiers. Routing names cannot change.
        force_download: Bypass the Hub cache (ignored for local paths).
        local_dir: Where Hub files are saved (ignored for local paths).
        **kwargs: Hub download kwargs (``revision``, ``token``, …).
    """
    obsolete = set(kwargs) & {"tokenizer", "pretrained", "image_tokenizer"}
    if obsolete:
        raise TypeError(f"Unsupported tokenizer arguments {sorted(obsolete)}; use tokenizers={{name: backend}}")
    if tokenizers is not None and not isinstance(tokenizers, Mapping):
        raise TypeError("tokenizers overrides must be a dictionary of names to backends")
    local = Path(repo_id_or_path)
    if local.exists():
        config_path = local / TOKENIZER_FILENAME
        if not config_path.is_file():
            raise FileNotFoundError(
                f"{config_path} is missing; save the tokenizer with "
                "save_tokenizer or push_model_to_hub(..., repo_id=)."
            )
        with config_path.open() as fh:
            config = json.load(fh)
    else:
        from huggingface_hub import hf_hub_download

        from mouse_core.models.io import _hub_repo_id_for_user

        hf_kwargs: dict[str, Any] = {"force_download": force_download, **kwargs}
        if local_dir is not None:
            hf_kwargs["local_dir"] = str(local_dir)
        hub_repo_id = _hub_repo_id_for_user(repo_id_or_path, token=kwargs.get("token"))
        config_path = Path(
            hf_hub_download(
                repo_id=hub_repo_id, filename=TOKENIZER_FILENAME, **hf_kwargs
            )
        )
        with config_path.open() as fh:
            config = json.load(fh)

    if config.get("format") != TOKENIZER_FORMAT:
        raise ValueError(
            "Unsupported tokenizer config format. Expected a MOUSE tokenizer "
            "saved with save_tokenizer or push_model_to_hub(..., repo_id=)."
        )
    saved_backends = config.get("tokenizers")
    if not isinstance(saved_backends, dict) or not saved_backends:
        raise ValueError("Saved tokenizer specification requires a nonempty tokenizers dictionary")
    if tokenizers is not None and set(tokenizers) - set(saved_backends):
        raise ValueError("tokenizers overrides must use names from the saved specification")
    tokenizers = {**saved_backends, **dict(tokenizers or {})}
    from mouse_core.data.callbacks import resolve_callable_ref

    fields = []
    for field in config["input_fields"]:
        field = dict(field)
        if isinstance(field.get("format"), dict):
            reference = field["format"]
            if set(reference) != {"callable"}:
                raise ValueError("Saved text format callback requires a callable reference")
            field["format"] = resolve_callable_ref(reference["callable"])
        if "format_functions" in field:
            field["format_functions"] = {name: resolve_callable_ref(ref)
                                         for name, ref in field["format_functions"].items()}
        fields.append(field)
    result = Tokenizer(
        input_fields=fields,
        numeric_encoders=config["numeric_encoders"],
        step_field=config["step_field"],
        episode_field=config["episode_field"],
        objective_fields=config.get("objective_fields") or (),
        tokenizers=tokenizers,
        hub_kwargs=kwargs,
    )
    if result.special_token_ids != config.get("special_token_ids", {}):
        raise ValueError("Special token IDs differ from the saved tokenizer vocabulary")
    # Preserve saved source identifiers when live callables override execution.
    result.tokenizer_sources = {name: result.tokenizer_sources[name] or source
                                for name, source in saved_backends.items()}
    return result
