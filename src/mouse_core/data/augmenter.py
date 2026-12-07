"""Step augmentation (train or eval).

I/O
---
* **in:** ``dict`` (one step)
* **out:** ``dict`` (values may be transformed)

Which columns are packed is the tokenizer's ``input_field``. This class
transforms values; ``output_field`` here is where the transformed value
is written. Compose in pipeline order::

    train_transform = compose(stages=(augmenter, tokenizer))
    eval_transform = tokenizer

Permute/scale/shift draws are keyed by ``seed_field`` so steps sharing that
id share draws within one :meth:`Augmenter.reseed` generation. Mask decisions
(``mask_prob``) are drawn independently per step.
Discrete permute specs remap ``input_field`` ids; optional
``input_vector_field`` / ``output_vector_field`` vectors share that
permutation (inverse-permuted along the last axis).
``DataLoader`` calls ``train_transform.reseed`` with a generation unique to
each sampled sequence, so every draw is a pure function
of ``(seed, sequence generation, seed_field value)`` no matter which worker
process builds the batch. Two windows that share a ``seed_field`` value still
get independent starting seeds; steps inside one window that share the value
share draws. The generation and its draw cache are per thread. Eval / decode
uses a second compose that omits the augmenter so raw values reach the model.
"""

from __future__ import annotations

import hashlib
import threading
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np


def _stable_hash(*parts: Any) -> int:
    """32-bit hash of ``parts`` that is stable across processes.

    Python's builtin ``hash`` is salted per process (``PYTHONHASHSEED``), so it
    cannot seed reproducible draws.
    """
    digest = hashlib.blake2s(repr(parts).encode("utf-8"), digest_size=4).digest()
    return int.from_bytes(digest, "little")


def _field_names(value: str | Sequence[str] | None) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        return (value,)
    return tuple(value)


@dataclass(frozen=True)
class _ScalarDraw:
    """Scalar draw used by direct scale/shift augmentations."""

    mean: float
    std: float = 0.0
    low: float | None = None
    high: float | None = None

    def __post_init__(self) -> None:
        if (self.low is None) != (self.high is None):
            raise ValueError("set both low and high, or neither.")

    def is_active(self, identity: float) -> bool:
        if self.low is not None and self.high is not None:
            lo, hi = sorted((float(self.low), float(self.high)))
            if lo == hi:
                return lo != identity
            return True
        return self.std != 0.0 or self.mean != identity

    def sample(self, rng: np.random.Generator) -> float:
        if self.low is not None and self.high is not None:
            lo, hi = sorted((float(self.low), float(self.high)))
            if lo == hi:
                return lo
            return float(rng.uniform(lo, hi))
        if self.std == 0.0:
            return float(self.mean)
        return float(rng.normal(self.mean, self.std))


@dataclass(frozen=True)
class SequenceAugmentFieldSpec:
    """Specification for augmenting a sparse event payload or legacy row field.

    Each spec has required ``input_field`` and a ``type``. Omitted
    ``output_field`` defaults to ``input_field``. Different names write
    outputs and leave inputs.
    Augmentation ``type`` values describe raw-data behavior, not embedding.
    ``descriptors=None`` matches any event; a mapping filters by its keys. Use ``Augmenter.events`` before ``Tokenizer.encode``.
    Optional fields do not create missing payload values.

    For ``type='discrete_permute'``, ``input_field`` values are
    ids in ``[0, vocab_size)`` remapped by the sampled permutation.
    ``input_vector_field`` names optional id-indexed vectors (for example
    ``q_star``) that share that permutation: each vector is reordered so
    ``values[perm[i]]`` stays aligned with remapped ids. Omitted
    ``output_vector_field`` defaults to ``input_vector_field``. Different
    names write outputs and leave inputs.
    ``type="discrete"`` supports masking/copying without permutation.
    Vector layout is never inferred from array shape.
    Missing or ``None`` fields are skipped without inserting outputs;
    associated value vectors are still transformed when present.
    """

    type: Literal["discrete", "discrete_permute", "linear", "image"]
    input_field: str | Sequence[str]
    descriptors: Mapping[str, Any] | None = None
    output_field: str | Sequence[str] | None = None
    input_vector_field: str | Sequence[str] | None = None
    output_vector_field: str | Sequence[str] | None = None
    vocab_size: int | None = None
    mask_prob: float = 0.0
    scale_in_low: float | None = None
    scale_out_low: float | None = None
    scale_in_high: float | None = None
    scale_out_high: float | None = None
    scale_mean: float = 1.0
    scale_std: float = 0.0
    scale_low: float | None = None
    scale_high: float | None = None
    shift_mean: float = 0.0
    shift_std: float = 0.0
    shift_low: float | None = None
    shift_high: float | None = None
    mask_value: Any = None

    def __post_init__(self) -> None:
        if self.descriptors is not None:
            from mouse_core.data.events import _descriptors
            object.__setattr__(self, "descriptors", _descriptors(self.descriptors))
        kind = self.type.lower()
        if kind not in ("discrete", "discrete_permute", "linear", "image"):
            raise ValueError(
                f"unknown augment type {self.type!r} for field {self.input_field!r}; "
                "expected one of ('discrete', 'discrete_permute', 'linear', 'image')."
            )
        object.__setattr__(self, "type", kind)
        if self.output_field is None:
            object.__setattr__(self, "output_field", self.input_field)
        if self.input_vector_field is not None and self.output_vector_field is None:
            object.__setattr__(self, "output_vector_field", self.input_vector_field)
        in_f = _field_names(self.input_field)
        out_f = _field_names(self.output_field)
        if len(in_f) != len(out_f):
            raise ValueError(
                f"field {self.input_field!r}: input_field/output_field arity mismatch"
            )
        in_v = _field_names(self.input_vector_field)
        out_v = _field_names(self.output_vector_field)
        if bool(in_v) != bool(out_v):
            raise ValueError(
                f"field {self.input_field!r}: output_vector_field requires "
                "input_vector_field"
            )
        if len(in_v) != len(out_v):
            raise ValueError(
                f"field {self.input_field!r}: input_vector_field/output_vector_field "
                "arity mismatch"
            )
        if not 0.0 <= self.mask_prob <= 1.0:
            raise ValueError(f"mask_prob for field {self.input_field!r} must be in [0, 1], got {self.mask_prob}.")
        if kind == "discrete_permute":
            if self.vocab_size is None or self.vocab_size <= 0:
                raise ValueError(f"field {self.input_field!r}: vocab_size must be positive for type='discrete_permute'.")
        if in_v:
            if kind != "discrete_permute":
                raise ValueError(
                    f"field {self.input_field!r}: input_vector_field requires type='discrete_permute'."
                )
            overlap = set(in_f) & set(in_v)
            if overlap:
                raise ValueError(
                    f"field {self.input_field!r}: input_vector_field names "
                    f"{sorted(overlap)} also appear on input_field; put ids on "
                    "input_field and id-indexed vectors on input_vector_field."
                )
        if self.vocab_size is not None and self.vocab_size <= 0:
            raise ValueError(f"field {self.input_field!r}: vocab_size must be positive.")
        self.linear_transform()
        self.scale_spec()
        self.shift_spec()
        if self._uses_direct_scale_shift():
            if self.type == "linear":
                raise ValueError(
                    f"field {self.input_field!r}: linear augmentation uses scale_in_low, "
                    "scale_out_low, scale_in_high, and scale_out_high."
                )
            if self.type in ("discrete", "discrete_permute"):
                raise ValueError(
                    f"field {self.input_field!r}: scale/shift parameters only apply to "
                    "type='image'; discrete fields support mask_prob "
                    "and mask_value."
                )

    @property
    def input_fields(self) -> tuple[str, ...]:
        return _field_names(self.input_field)

    @property
    def output_fields(self) -> tuple[str, ...]:
        return _field_names(self.output_field)

    @property
    def input_vector_fields(self) -> tuple[str, ...]:
        return _field_names(self.input_vector_field)

    @property
    def output_vector_fields(self) -> tuple[str, ...]:
        return _field_names(self.output_vector_field)

    def scale_spec(self) -> _ScalarDraw:
        return _ScalarDraw(self.scale_mean, self.scale_std, self.scale_low, self.scale_high)

    def shift_spec(self) -> _ScalarDraw:
        return _ScalarDraw(self.shift_mean, self.shift_std, self.shift_low, self.shift_high)

    def _uses_direct_scale_shift(self) -> bool:
        return (
            self.scale_mean != 1.0
            or self.scale_std != 0.0
            or self.scale_low is not None
            or self.scale_high is not None
            or self.shift_mean != 0.0
            or self.shift_std != 0.0
            or self.shift_low is not None
            or self.shift_high is not None
        )

    def linear_transform(self) -> tuple[float, float]:
        endpoints = (
            self.scale_in_low,
            self.scale_out_low,
            self.scale_in_high,
            self.scale_out_high,
        )
        if all(value is None for value in endpoints):
            return (1.0, 0.0)
        if self.type != "linear":
            raise ValueError(
                f"field {self.input_field!r}: scale_in_*/scale_out_* endpoints require type='linear'."
            )
        if any(value is None for value in endpoints):
            raise ValueError(
                f"field {self.input_field!r}: set scale_in_low, scale_out_low, scale_in_high, "
                "and scale_out_high together."
            )
        scale_in_low = self.scale_in_low
        scale_out_low = self.scale_out_low
        scale_in_high = self.scale_in_high
        scale_out_high = self.scale_out_high
        assert scale_in_low is not None
        assert scale_out_low is not None
        assert scale_in_high is not None
        assert scale_out_high is not None
        in_low = float(scale_in_low)
        out_low = float(scale_out_low)
        in_high = float(scale_in_high)
        out_high = float(scale_out_high)
        if in_low == in_high:
            raise ValueError(f"field {self.input_field!r}: scale_in_low and scale_in_high must differ.")
        scale = (out_high - out_low) / (in_high - in_low)
        shift = out_low - in_low * scale
        return (scale, shift)

    def is_active(self) -> bool:
        linear_scale, linear_shift = self.linear_transform()
        return (
            self.type == "discrete_permute"
            or self.mask_prob > 0.0
            or self.input_fields != self.output_fields
            or linear_scale != 1.0
            or linear_shift != 0.0
            or (self.type == "image" and self.scale_spec().is_active(1.0))
            or (self.type == "image" and self.shift_spec().is_active(0.0))
        )


class Augmenter:
    """Augment sparse event payloads or individual legacy row dictionaries.

    ``events(events)`` preserves the source envelope and transforms each
    payload independently. Omitted descriptor filters match all events; supplied keys limit a transform. Missing or ``None`` fields are skipped.
    Compose ``augmenter.events`` with
    ``tokenizer.encode``; reseeding is forwarded through bound methods.

    ``seed_field`` is required: permute/scale/shift draws are keyed by that
    field's value so steps that share an id (e.g. the same episode) share draws
    within one :meth:`reseed` generation. ``DataLoader`` gives each sampled
    sequence its own generation, so the same index on two rollouts starts
    from two seeds. Call :meth:`reseed` to advance to a new draw set for
    every key. Mask decisions (``mask_prob``) are drawn independently per
    step (one draw per field spec per call), from a stream seeded by the
    base seed and generation.
    ``type="discrete_permute"`` specs remap ``input_field`` ids; set
    ``input_vector_field`` / ``output_vector_field`` for id-indexed vectors
    that must stay aligned with those ids (they share the same sampled
    permutation).
    """

    def __init__(
        self,
        *,
        fields: Sequence[Mapping[str, Any] | SequenceAugmentFieldSpec],
        seed_field: str,
        enabled: bool = True,
        seed: int | None = None,
    ) -> None:
        self.enabled = enabled
        self.fields = tuple(_coerce_field(spec) for spec in fields)
        self.seed_field = seed_field
        self._base_seed = seed
        self._generation = 0
        self._lock = threading.Lock()
        self._tls = threading.local()

    def __getstate__(self):
        """Serialize configuration and draws, rebuilding synchronization per worker."""
        state = {key: value for key, value in self.__dict__.items()
                 if key not in {"_lock", "_tls"}}
        state["_thread_state"] = self._tls.__dict__.copy()
        return state

    def __setstate__(self, state):
        state = state.copy()
        thread_state = state.pop("_thread_state")
        self.__dict__.update(state)
        self._lock = threading.Lock()
        self._tls = threading.local()
        self._tls.__dict__.update(thread_state)

    def __deepcopy__(self, memo):
        """Copy configuration and calling-thread draws without sharing locks."""
        clone = type(self).__new__(type(self))
        memo[id(self)] = clone
        for key, value in self.__dict__.items():
            if key not in {"_lock", "_tls"}:
                setattr(clone, key, deepcopy(value, memo))
        clone._lock = threading.Lock()
        clone._tls = threading.local()
        clone._tls.__dict__.update(deepcopy(self._tls.__dict__, memo))
        return clone

    def __call__(self, step: dict, *, descriptors: Mapping[str, Any] | None = None) -> dict:
        """Return an augmented copy of ``step``."""
        if not (self.enabled and any(spec.is_active() for spec in self.fields)):
            return step
        row = dict(step)
        descriptors = descriptors or {}
        draws = self._draws_for_step(row)
        for index, spec in enumerate(self.fields):
            if any(k not in (descriptors or {}) or descriptors[k] != v
                   for k, v in (spec.descriptors or {}).items()):
                continue
            draw = draws[index]
            mask_this_step = self._sample_mask(spec)
            for in_f, out_f in zip(spec.input_fields, spec.output_fields):
                value = row.get(in_f)
                if value is None:
                    continue
                value = self._apply_permutation(spec, draw, value)
                value = self._apply_scale_shift(spec, draw, value)
                row[out_f] = self._mask_or_value(spec, value, mask_this_step)
            for in_f, out_f in zip(spec.input_vector_fields, spec.output_vector_fields):
                if row.get(in_f) is None:
                    continue
                row[out_f] = self._apply_value_permutation(spec, draw, row[in_f])
        return row

    def events(self, events):
        """Augment event payloads with draws keyed by their envelope seed field.

        Missing or ``None`` fields are skipped. Events are never
        merged, and their source data and sampling indices remain unchanged.
        """
        from mouse_core.data.event_transform import _record
        from mouse_core.data.events import EventLog
        result = []
        for source in events:
            event = _record(source, encoded_payload=not isinstance(events, EventLog))
            payload = event["payload"]
            if self.seed_field in payload:
                raise ValueError("Event augmentation seed must come from the event envelope")
            row = self({**payload, self.seed_field: event[self.seed_field]}, descriptors=event['descriptors'])
            row.pop(self.seed_field, None)
            result.append({**event, "payload": row})
        return result

    def reseed(self, *, generation: int | None = None) -> None:
        """Move the calling thread to a new draw set for every ``seed_field`` key.

        Within one generation, steps that share the seed-field value share
        permute/scale/shift draws; the mask stream restarts per generation.
        Draws are a pure function of ``(seed, generation, seed_field value)``.

        ``generation=None`` advances a shared counter and pins the new value
        on this thread (a thread on an older pin is not disturbed).
        ``generation=k`` pins ``k`` on this thread without touching the
        counter — ``DataLoader`` passes a unique generation per sampled
        sequence (``batch_index * stride + sequence_index``). The stride
        covers every generation that batch draws, so the next batch does not
        collide, and two sequences that share a ``seed_field`` value get
        different starting seeds. Either way the calling thread's draw
        cache is dropped.
        """
        if generation is None:
            with self._lock:
                self._generation += 1
                gen = self._generation
        else:
            gen = int(generation)
        self._tls.generation = gen
        self._tls.draw_cache = {}
        self._tls.mask_rng = None

    def fork(self, *, seed: int | None = None) -> Augmenter:
        """Create an equivalent augmenter with a different base seed."""
        return Augmenter(
            enabled=self.enabled,
            seed=seed,
            fields=self.fields,
            seed_field=self.seed_field,
        )

    def _generation_for_call(self) -> int:
        pinned = getattr(self._tls, "generation", None)
        if pinned is not None:
            return int(pinned)
        return self._generation

    def _thread_draw_cache(self) -> dict[tuple[int, Any], dict[int, dict[str, Any]]]:
        """This thread's ``(generation, key) -> draws`` cache (created on first use)."""
        cache = getattr(self._tls, "draw_cache", None)
        if cache is None:
            cache = {}
            self._tls.draw_cache = cache
        return cache

    def _draws_for_step(self, step: dict) -> dict[int, dict[str, Any]]:
        if self.seed_field not in step:
            raise KeyError(
                f"Augmenter seed_field {self.seed_field!r} missing from step "
                f"(have {sorted(step)})"
            )
        key = step[self.seed_field]
        if hasattr(key, "item"):
            try:
                key = key.item()
            except Exception:
                pass
        generation = self._generation_for_call()
        cache_key = (generation, key)
        cache = self._thread_draw_cache()
        cached = cache.get(cache_key)
        if cached is not None:
            return cached
        base = 0 if self._base_seed is None else int(self._base_seed)
        rng = np.random.default_rng(
            np.random.SeedSequence(
                [base, generation, _stable_hash(self.seed_field, key)]
            )
        )
        draws = {
            index: self._draw_field(spec, rng)
            for index, spec in enumerate(self.fields)
        }
        cache[cache_key] = draws
        return draws

    def _draw_field(
        self,
        spec: SequenceAugmentFieldSpec,
        rng: np.random.Generator,
    ) -> dict[str, Any]:
        if spec.type == "discrete_permute":
            assert spec.vocab_size is not None
            perm = rng.permutation(spec.vocab_size)
        else:
            perm = None
        scale_spec = spec.scale_spec()
        shift_spec = spec.shift_spec()
        linear_scale, linear_shift = spec.linear_transform()
        return {
            "perm": perm,
            "inverse_perm": _inverse_permutation(perm) if perm is not None else None,
            "scale": (
                linear_scale
                if spec.type == "linear"
                else scale_spec.sample(rng)
                if scale_spec.is_active(1.0)
                else 1.0
            ),
            "shift": (
                linear_shift
                if spec.type == "linear"
                else shift_spec.sample(rng)
                if shift_spec.is_active(0.0)
                else 0.0
            ),
        }

    def _apply_permutation(self, spec: SequenceAugmentFieldSpec, draw: dict[str, Any], value: Any) -> Any:
        perm = draw["perm"]
        if perm is None:
            return value
        arr = np.asarray(value)
        if arr.ndim > 0:
            raise ValueError(
                f"Cannot permute {spec.input_field!r} as an id; got array of "
                f"shape {arr.shape}. Put id-indexed vectors on "
                "input_vector_field=/output_vector_field=."
            )
        if arr.dtype.kind not in "iu":
            raise ValueError(
                f"Cannot permute {spec.input_field!r} value {value!r}; expected an integer id."
            )
        idx = int(value)
        if idx < 0 or idx >= len(perm):
            raise ValueError(f"Cannot permute {spec.input_field!r} value {idx}; expected it in [0, {len(perm)}).")
        return int(perm[idx])

    def _apply_value_permutation(
        self, spec: SequenceAugmentFieldSpec, draw: dict[str, Any], value: Any
    ) -> Any:
        inverse_perm = draw["inverse_perm"]
        if inverse_perm is None:
            return _copy_value(value)
        return _permute_indexed_values(spec, value, inverse_perm)

    def _apply_scale_shift(self, spec: SequenceAugmentFieldSpec, draw: dict[str, Any], value: Any) -> Any:
        scale = float(draw["scale"])
        shift = float(draw["shift"])
        if scale == 1.0 and shift == 0.0:
            return _copy_value(value)
        if spec.type == "image":
            return _scale_shift_image(value, scale, shift)
        if spec.type == "linear":
            return _scale_shift_value(value, scale, shift)
        return value

    def _mask_rng(self) -> np.random.Generator:
        """Per-thread mask stream, restarted at each generation.

        Mask decisions are per step: each call draws the next value from this
        stream, so steps sharing a ``seed_field`` key still mask independently.
        """
        generation = self._generation_for_call()
        rng = getattr(self._tls, "mask_rng", None)
        if rng is None or getattr(self._tls, "mask_rng_generation", None) != generation:
            base = 0 if self._base_seed is None else int(self._base_seed)
            rng = np.random.default_rng(
                np.random.SeedSequence([base, generation, _stable_hash("mask")])
            )
            self._tls.mask_rng = rng
            self._tls.mask_rng_generation = generation
        return rng

    def _sample_mask(self, spec: SequenceAugmentFieldSpec) -> bool:
        if spec.mask_prob <= 0.0:
            return False
        return bool(self._mask_rng().random() < spec.mask_prob)

    def _mask_or_value(
        self, spec: SequenceAugmentFieldSpec, value: Any, mask: bool
    ) -> Any:
        if not mask:
            return value
        if spec.mask_value is not None:
            return _copy_value(spec.mask_value)
        return _zero_like(value)


def _coerce_field(spec: Mapping[str, Any] | SequenceAugmentFieldSpec) -> SequenceAugmentFieldSpec:
    if isinstance(spec, SequenceAugmentFieldSpec):
        return spec
    data = dict(spec)
    return SequenceAugmentFieldSpec(**data)


def _scale_shift_value(value: Any, scale: float, shift: float) -> Any:
    arr = np.asarray(value)
    if arr.ndim == 0:
        return float(arr) * scale + shift
    return (arr.astype(np.float64) * scale + shift).tolist()


def _scale_shift_image(value: Any, scale: float, shift: float) -> Any:
    arr = np.asarray(value)
    scaled = np.rint(arr.astype(np.float64) * scale + shift).clip(0, 255).astype(np.int64)
    if scaled.ndim == 0:
        return int(scaled)
    return scaled.tolist()


def _zero_like(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return np.zeros_like(value).tolist()
    if isinstance(value, Mapping):
        return {key: _zero_like(item) for key, item in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, str | bytes | bytearray):
        return [_zero_like(item) for item in value]
    if isinstance(value, float):
        return 0.0
    return 0


def _copy_value(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.copy().tolist()
    if isinstance(value, Mapping):
        return {key: _copy_value(item) for key, item in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, str | bytes | bytearray):
        return [_copy_value(item) for item in value]
    return value


def _inverse_permutation(perm: np.ndarray) -> np.ndarray:
    inverse = np.empty_like(perm)
    inverse[perm] = np.arange(len(perm))
    return inverse


def _permute_indexed_values(
    spec: SequenceAugmentFieldSpec, value: Any, inverse_perm: np.ndarray
) -> Any:
    arr = np.asarray(value)
    if arr.ndim == 0 or arr.shape[-1] != len(inverse_perm):
        width = arr.shape[-1] if arr.ndim > 0 else 1
        raise ValueError(
            f"Cannot permute {spec.input_vector_field!r} with width {width}; "
            f"expected {len(inverse_perm)} values."
        )
    out = np.take(arr, inverse_perm, axis=-1)
    if out.ndim == 0:
        return float(out)
    return out.tolist()
