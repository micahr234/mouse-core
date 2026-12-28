"""Sample complete event sequences into one sample, event, or token budget per batch.

Each sampled segment is an independent sequence. Token-level ``sequence_ids`` live in inputs; step-level
``sequence_ids`` and prediction-level ``step_ids`` live in objective_data.
The loader returns
``(inputs, objective_data)``. A budget limits the whole returned batch.

``num_workers=0`` prepares synchronously. Positive worker counts use persistent
spawned processes and bounded, reusable shared-memory result slots. Transforms
(including notebook-local functions) are serialized once at worker startup.
In-memory source datasets are persisted to scoped, memory-mapped snapshots before
spawning; unchanged sources reuse their files on refresh. Transforms should avoid
capturing source stores or unbounded decoded caches. Returned arrays are owned by
the consumer and survive refresh/close.

Batch k uses its own random.Random stream. Each sampled segment is reseeded
with k * (budget + 1) + attempt. In-order delivery preserves that stream across
worker counts. Unordered delivery depends on worker timing. Refresh updates
source snapshots for future jobs while keeping workers and prefetched batches.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass
from functools import partial
from random import Random, SystemRandom
from time import perf_counter
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np
from tensordict import TensorDict

from mouse_core.data.callbacks import accepts_context
from mouse_core.data.datastore import _normalize_value, _finite_float, _invalid_constant
from mouse_core.data.process_batches import ProcessBatches
from mouse_core.data.dataset_snapshot import DatasetSnapshot
from mouse_core.data.sample_index import SampleChecks, sample_index
from mouse_core.data.step_sampling import _step_spans, _validate_step_ranges
from mouse_core.data.token_batch import StepTokens, pack_token_batch

if TYPE_CHECKING:
    import torch

    from mouse_core.data.datastore import Datastore


EventSequenceTransform = Callable[..., list[StepTokens]]

@dataclass(frozen=True)
class _SnapshotConfig:
    """Immutable sampling snapshot selected when each job is submitted."""

    datasets: tuple[Any, ...]
    ns: tuple[int, ...]
    probs: np.ndarray
    events_budget: int | None
    token_budget: int | None
    sample_budget: int | None
    index_field: str | None
    sample_field: str | None
    runs: tuple[np.ndarray, ...]
    checks: tuple[SampleChecks, ...]


def _fetch_snapshot_batch(index, *, snapshot, entropy, transform, context=None):
    return _fetch_one_batch(snapshot, entropy, index, transform, context=context)


class _ColumnView(Mapping[str, Any]):
    """Lazy column access over a HF dataset (or slice) for sample callables."""

    def __init__(self, *, ds: Any, offset: int = 0, n: int | None = None) -> None:
        self._ds = ds
        self._offset = int(offset)
        self._n = int(len(ds) if n is None else n)
        self._cache: dict[str, np.ndarray] = {}

    def __getitem__(self, key: str) -> np.ndarray:
        if key not in self._cache:
            if key not in self._ds.column_names:
                raise KeyError(
                    f"sample condition requires column {key!r}; "
                    f"store has {sorted(self._ds.column_names)}"
                )
            # Project before slicing so boundary scans do not materialize the
            # payload (often by far the largest column) or other unused fields.
            column = self._ds[key][self._offset : self._offset + self._n]
            self._cache[key] = _column_array(column=column, n=self._n, field=key)
        return self._cache[key]

    def __iter__(self):
        return iter(self._ds.column_names)

    def __len__(self) -> int:
        return len(self._ds.column_names)


def _column_array(*, column: Any, n: int, field: str) -> np.ndarray:
    """Column as a length-``n`` numpy array (object columns unwrapped)."""
    values = np.asarray(column)
    if values.dtype != object and values.shape == (n,):
        return values
    raw = list(column)
    if len(raw) != n:
        raise ValueError(
            f"{field} length ({len(raw)}) does not match the store ({n})."
        )
    out = np.empty(n, dtype=object)
    for i, value in enumerate(raw):
        out[i] = _normalize_value(value)
    # Prefer a numeric array when every cell is a plain number.
    try:
        numeric = np.asarray(out.tolist())
    except (TypeError, ValueError):
        return out
    if numeric.shape == (n,) and numeric.dtype != object:
        return numeric
    return out


def _sample_runs(*, ds: Any, sample_field: str) -> np.ndarray:
    """``[n_runs, 2]`` int64 ``(start, exclusive_end)`` of equal ``sample_field`` values.

    A run is every contiguous row that shares one scalar value. The first
    row opens a run; each later row whose value differs from the previous
    row opens the next one.
    """
    n = len(ds)
    if n == 0:
        return np.zeros((0, 2), dtype=np.int64)
    if sample_field.startswith("payload."):
        key = sample_field.removeprefix("payload.")
        try:
            values = np.empty(n, dtype=object)
            values[:] = [json.loads(payload)[key] for payload in ds["payload"]]
        except KeyError as exc:
            raise KeyError(f"sample_field {sample_field!r} is missing from an event payload") from exc
    else:
        if sample_field not in ds.column_names:
            raise KeyError(f"sample_field {sample_field!r} is not a column; store has {sorted(ds.column_names)}")
        values = np.asarray(_ColumnView(ds=ds, offset=0, n=n)[sample_field])
    if values.shape != (n,):
        raise ValueError(
            f"sample_field {sample_field!r} must be a scalar column of length {n}, "
            f"got shape {tuple(values.shape)}."
        )
    if values.dtype == object and any(
        isinstance(value, (list, tuple, dict, np.ndarray)) for value in values
    ):
        raise ValueError(
            f"sample_field {sample_field!r} must be a scalar column of length {n}, "
            f"got nested values."
        )
    if n == 1:
        return np.array([[0, 1]], dtype=np.int64)
    change = np.asarray(values[1:] != values[:-1], dtype=bool)
    boundary = np.flatnonzero(change).astype(np.int64, copy=False) + 1
    starts = np.concatenate([np.zeros(1, dtype=np.int64), boundary])
    ends = np.concatenate([boundary, np.array([n], dtype=np.int64)])
    return np.stack([starts, ends], axis=1)


def _event_sample_ranges(*, ds, sample_field, sample_ranges, step_field=None,
                         episode_field: str | None = "episode_index") -> np.ndarray:
    """Validate source-event windows chosen by a domain's sampling policy."""
    # Old unindexed stores retain their explicit domain sampling policy. Newly
    # collected indexed datasets always enforce step boundaries, even for a
    # caller-supplied range function.
    if step_field is None and "step_index" in ds.column_names:
        step_field = "step_index"
    ranges: np.ndarray
    if sample_ranges is None:
        if step_field is not None and sample_field == step_field:
            ranges = np.asarray([(start, end) for start, end, _ in
                                 _step_spans(ds, step_field=step_field, episode_field=episode_field)])
        else:
            ranges = _sample_runs(ds=ds, sample_field=sample_field)
    else:
        ranges = np.asarray(list(sample_ranges(ds)))
    if ranges.size == 0:
        return np.zeros((0, 2), dtype=np.int64)
    if ranges.ndim != 2 or ranges.shape[1] != 2 or ranges.dtype.kind not in "iu":
        raise ValueError("sample_ranges must return integer (start, exclusive_end) event offsets")
    if np.any(ranges[:, 0] < 0) or np.any(ranges[:, 1] > len(ds)) or np.any(ranges[:, 0] >= ranges[:, 1]):
        raise ValueError("sample_ranges must select nonempty windows within the event log")
    if step_field is not None:
        _validate_step_ranges(ds, ranges, step_field=step_field, episode_field=episode_field)
    return ranges.astype(np.int64)


def _rows_from_slice(
    *,
    ds: Any,
    start: int,
    end: int,
    index_field: str | None,
) -> list[dict]:
    """Materialize ``ds[start:end]`` as a list of row dicts."""
    hf_slice = ds[start:end]
    count = end - start
    rows = [
        {k: _normalize_value(hf_slice[k][i]) for k in hf_slice} for i in range(count)
    ]
    if index_field is not None:
        for i, row in enumerate(rows):
            if index_field in row:
                raise ValueError("Event overlays cannot replace source fields")
            row[index_field] = start + i
    return rows


def _fetch_sequence(cfg, rng: Random, rejected):
    """Choose a candidate; exclusions are batch-local for worker-independent RNG."""
    probabilities = cfg.probs
    available = None
    if any(rejected):
        available = [np.asarray([i for i in range(len(runs)) if i not in excluded], dtype=np.int64)
                     for runs, excluded in zip(cfg.runs, rejected)]
        probabilities = cfg.probs * np.asarray([
            len(left) / len(runs) if len(runs) else 0 for left, runs in zip(available, cfg.runs)])
        if probabilities.sum() == 0:
            raise ValueError("Cannot sample batches: no eligible samples in the stores.")
    elif sum(cfg.ns) == 0:
        raise ValueError("Cannot sample batches: no eligible samples in the stores.")
    store_idx = rng.choices(range(len(cfg.datasets)), weights=probabilities.tolist(), k=1)[0]
    runs = cfg.runs[store_idx]
    pick = rng.randrange(len(runs) if available is None else len(available[store_idx]))
    if available is not None:
        pick = int(available[store_idx][pick])
    return store_idx, pick, int(runs[pick, 0]), int(runs[pick, 1])


def batch_rng(seed: int, batch_index: int, *, namespace: str = "batch") -> Random:
    """Return an independent Python RNG keyed by stream name, seed and zero-based index."""
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if type(batch_index) is not int or batch_index < 0:
        raise ValueError("batch_index must be a nonnegative integer")
    return Random(f"{namespace}:{seed}:{batch_index}")


def _sequence_generation(*, batch_index: int, sequence_index: int, stride: int) -> int:
    """Unique augmenter generation for one sampled segment of batch ``k``.

    ``stride`` is ``budget + 1``. The budget is
    ``sample_budget``, ``events_budget`` or ``token_budget``. Each segment costs at least
    one unit, so a fill draws at most ``budget + 1`` generations and the
    next batch does not collide.
    """
    return batch_index * stride + sequence_index


def _tokenize_event_window(
    *,
    ds: Any,
    start: int,
    end: int,
    index_field: str | None,
    transform: EventSequenceTransform,
    context=None,
    events=None,
) -> list[StepTokens]:
    """Tokenize one complete ordered event sample, without trimming it."""
    if events is None:
        events = _decoded_events(ds, start, end, index_field)
    encoded = transform(events) if context is None else transform(events, context=context)
    if not isinstance(encoded, list) or not encoded or not all(isinstance(item, StepTokens) for item in encoded):
        raise TypeError("Event transform must return a nonempty list of StepTokens readouts")
    return encoded


def _decoded_events(ds, start, end, index_field):
    events = _rows_from_slice(ds=ds, start=start, end=end, index_field=index_field)
    for offset, event in enumerate(events, start):
        try:
            payload = json.loads(event["payload"], parse_float=_finite_float,
                                 parse_constant=_invalid_constant)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Event {offset} payload must be a valid finite JSON object") from exc
        if not isinstance(payload, dict):
            raise ValueError(f"Event {offset} payload must be a JSON object")
        event["payload"] = payload
        from mouse_core.data.events import _tags
        event["tags"] = _tags(json.loads(event["tags"]))
    return events


def _checked_sample(ds, start, end, index_field, checks, pick):
    if checks.status[pick] == 2:
        return False, None
    events = _decoded_events(ds, start, end, index_field)
    return checks.accepts(pick, events), events


def _segment_token_count(steps: list[StepTokens]) -> int:
    """All tokens emitted by one complete sample."""
    return sum(step.T for step in steps)


def _append_window(
    *,
    steps: list[StepTokens],
    sequence_ids: list[int],
    window: list[StepTokens],
    sequence_id: int,
) -> None:
    if not window:
        return
    steps.extend(window)
    sequence_ids.extend([sequence_id] * len(window))


def _budget_of(cfg: _SnapshotConfig) -> tuple[int, str, str]:
    """``(limit, parameter name, unit)`` for the active budget."""
    if cfg.sample_budget is not None:
        return cfg.sample_budget, "sample_budget", "samples"
    if cfg.token_budget is not None:
        return cfg.token_budget, "token_budget", "packed tokens"
    assert cfg.events_budget is not None
    return cfg.events_budget, "events_budget", "source events"


def _fetch_budget_batch(
    cfg: _SnapshotConfig,
    entropy: int,
    k: int,
    transform: EventSequenceTransform,
    *, context=None,
) -> tuple[TensorDict, TensorDict]:
    """Fill one budget with whole, independently sampled sequences."""
    budget, name, unit = _budget_of(cfg)
    count_tokens = cfg.token_budget is not None
    rng = batch_rng(entropy, k)
    reseed = getattr(transform, "reseed", None)
    steps: list[StepTokens] = []
    sequence_ids: list[int] = []
    n_sequences = 0
    used = 0
    added = 0
    attempt = 0
    rejected: list[set[int]] = [set() for _ in cfg.datasets]
    while True:
        store_idx, pick, start, end = _fetch_sequence(cfg, rng, rejected)
        ds, checks = cfg.datasets[store_idx], cfg.checks[store_idx]
        accepted, events = _checked_sample(ds, start, end, cfg.index_field, checks, pick)
        if not accepted:
            rejected[store_idx].add(pick)
            continue
        if callable(reseed):
            reseed(
                generation=_sequence_generation(
                    batch_index=k,
                    sequence_index=attempt,
                    stride=budget + 1,
                )
            )
        attempt += 1
        # Event counts are known before decoding or tokenizing.
        if cfg.events_budget is not None and used + (end - start) > budget:
            if added == 0:
                raise ValueError(
                    f"Sampled segment is {end - start} {unit} and does not fit "
                    f"in {name}={budget}."
                )
            break
        window = _tokenize_event_window(
            ds=ds,
            start=start,
            end=end,
            index_field=cfg.index_field,
            transform=transform,
            context=context,
            events=events,
        )
        cost = (1 if cfg.sample_budget is not None else
                _segment_token_count(window) if count_tokens else end - start)
        if cost < 1:
            raise ValueError(
                f"Sampled segment produced no {unit} "
                f"(start={start}, exclusive_end={end})."
            )
        if used + cost > budget:
            if added == 0:
                raise ValueError(
                    f"Sampled segment is {cost} {unit} and does not fit "
                    f"in {name}={budget}."
                )
            break
        _append_window(
            steps=steps,
            sequence_ids=sequence_ids,
            window=window,
            sequence_id=n_sequences,
        )
        used += cost
        n_sequences += 1
        added += 1
        if cfg.sample_budget is not None and used == budget:
            break
    return pack_token_batch(
        steps=steps,
        sequence_ids=sequence_ids,
        batch_size=n_sequences,
    )


def _fetch_one_batch(
    cfg: _SnapshotConfig,
    entropy: int,
    k: int,
    transform: EventSequenceTransform,
    *, context=None,
) -> tuple[TensorDict, TensorDict]:
    """Build batch ``k``."""
    return _fetch_budget_batch(cfg, entropy, k, transform, context=context)


class DataLoader:
    """Sample contiguous event sequences, tokenize each whole sample, pack.

    Parameters
    ----------
    stores :
        A single ``Datastore`` or a list of them. Each store is snapshotted
        at construction (and on :meth:`refresh`) via ``Datastore.to_dataset()``.
    events_budget :
        Source events per batch. Whole samples are added until the next sample
        would pass the budget. A sample that does not fit is left out.
        The first sample of a batch is left out too when it alone is over
        the budget, and that raises. Pass exactly one of ``events_budget``,
        ``token_budget``, or ``sample_budget``. Requires a sample boundary policy.
    sample_budget :
        Exact number of complete eligible samples per batch, sampled with
        replacement. Each selected range counts once regardless of its event
        or token length; samples are never trimmed. Select complete episodes
        with ``sample_field`` or ``sample_ranges`` and use ``sample_eligible``
        to exclude unfinished episodes. Token length and memory use can vary.
    sample_field :
        Scalar column that defines a sample. A sample is every contiguous
        row that shares one value in this column. Each sample is one
        sequence, so attention and loss do not cross a value change.
    sample_ranges :
        Alternative callable receiving the raw event dataset and returning
        (start, exclusive_end) event offsets. Supports overlapping windows;
        indexed datasets require whole steps within one episode. Use
        a function defined by the caller to select episodes or step windows.
        Pass this or sample_field. Range functions must depend only on the
        dataset and fixed policy settings; replace the callable to change policy.
    sample_eligible :
        Optional deterministic predicate receiving selected events with decoded
        dictionary payloads. False skips the candidate. Core always checks that
        payloads are finite JSON objects before calling this predicate or the
        transform; malformed data raises. Eligibility must depend only on the
        events and must not mutate them. Replace the callable to change policy.
        Results are shared across workers and reused for unchanged candidates.
    step_field / episode_field :
        Boundary fields for validating sample ranges, including ``payload.key``
        paths. The standard ``step_index`` column is detected automatically;
        set ``step_field`` explicitly for custom markers. ``episode_field``
        defaults to ``episode_index``. Use the same fields as Tokenizer.
    token_budget :
        Packed tokens per batch, including episode prompts emitted by the
        tokenizer. Whole samples are added until the next
        sample would pass the budget. A sample that does not fit is left
        out. The first sample of a batch is left out too when it alone is
        over the budget, and that raises. Mutually exclusive with
        ``events_budget`` and ``sample_budget``. Requires a sample boundary policy.
    transform :
        Required ``list[event] → list[StepTokens]`` callable applied once per sample.
        Compose pipeline stages outside the loader; packing is loader-owned.
    index_field :
        Optional key. When set, each source event is stamped with its absolute
        store offset under this name before ``transform`` runs.
    weights / weight_mode / prefetch / num_workers :
        Sampling and worker controls. ``num_workers`` is required: ``0`` is
        in-process; ``> 0`` uses spawned processes with shared-memory batch transfer.
    in_order :
        True returns batches in submission order, preserving the seeded stream
        across worker counts. False returns ready batches without waiting for
        slower earlier jobs; delivery order then depends on worker timing.
        Refresh preserves queued jobs and their IDs in both modes. Unused with
        no workers.
    context_for_batch :
        Optional ``fn(batch_index) -> mapping``, evaluated once in the parent
        process as each zero-based batch is scheduled. A snapshot travels with
        that job and is passed as ``context=`` to the transform. Use ``compose``
        to forward it only to stages declaring ``*, context``. Treat context as
        read-only: the top-level mapping is immutable, nested values are owned
        by that batch. Keep it small; result tensors still use shared memory.
        Prefetched jobs keep their scheduled context across ``refresh()``.
        Only newly submitted jobs evaluate the current context schedule.
    seed :
        Entropy of the batch stream. Batch ``k`` is a pure function of
        ``(seed, k, snapshot, context)`` for any ``num_workers`` (see module
        docstring). ``None`` draws fresh entropy available as ``resolved_seed``.
    start_batch :
        First zero-based batch to schedule. With ordered delivery and identical
        sources, transform and context, this reproduces a suffix of the stream.
        A batch index alone cannot restore prefetched jobs from older snapshots.
    """

    def __init__(
        self,
        *,
        stores: Datastore | list[Datastore],
        transform: EventSequenceTransform,
        events_budget: int | None = None,
        token_budget: int | None = None,
        sample_budget: int | None = None,
        sample_field: str | None = None,
        sample_ranges: Callable | None = None,
        sample_eligible: Callable | None = None,
        step_field: str | None = None,
        episode_field: str | None = "episode_index",
        index_field: str | None = None,
        weights: list[float] | None = None,
        weight_mode: str = "per_store",
        prefetch: int = 4,
        in_order: bool = True,
        num_workers: int,
        seed: int | None = None,
        start_batch: int = 0,
        context_for_batch: Callable[[int], Mapping[str, Any]] | None = None,
    ) -> None:
        from mouse_core.data.datastore import Datastore as _DS

        self._pool: ProcessBatches | None = None
        self._snapshots: list[DatasetSnapshot] = []
        self._snapshot_seconds = 0.0
        self._last_worker_diagnostics: dict[str, int | float | None] = {
            "worker_payload_bytes": 0, "worker_startup_seconds": None}
        self._closed = False
        if type(start_batch) is not int or start_batch < 0:
            raise ValueError("start_batch must be a nonnegative integer")
        self._next_k = start_batch

        if isinstance(stores, _DS):
            stores = [stores]
        if not stores or not all(isinstance(s, _DS) for s in stores):
            raise TypeError("DataLoader requires a Datastore or a non-empty list of Datastores.")
        if not callable(transform):
            raise TypeError(
                "DataLoader requires transform= "
                "(callable list[event] → list[StepTokens], e.g. compose(...))."
            )
        if weight_mode not in ("per_store", "per_event"):
            raise ValueError(f"weight_mode must be 'per_store' or 'per_event', got {weight_mode!r}")
        if sum(value is not None for value in (events_budget, token_budget, sample_budget)) != 1:
            raise ValueError(
                "Pass exactly one of events_budget, token_budget, or sample_budget."
            )
        if sample_budget is not None and (type(sample_budget) is not int or sample_budget < 1):
            raise ValueError("sample_budget must be a positive integer.")
        if events_budget is not None and events_budget < 1:
            raise ValueError(f"events_budget must be >= 1, got {events_budget}.")
        if token_budget is not None and token_budget < 1:
            raise ValueError(f"token_budget must be >= 1, got {token_budget}.")
        if (sample_field is None) == (sample_ranges is None):
            raise ValueError("Pass exactly one of sample_field or sample_ranges")
        if sample_field is not None and (not isinstance(sample_field, str) or not sample_field):
            raise ValueError("sample_field must be a non-empty column name")
        if sample_ranges is not None and not callable(sample_ranges):
            raise TypeError("sample_ranges must be callable")
        if sample_eligible is not None and not callable(sample_eligible):
            raise TypeError("sample_eligible must be callable")
        if index_field in ('tags', "payload"):
            raise ValueError("index_field cannot overwrite tags or payload")
        if prefetch < 1:
            raise ValueError(f"prefetch must be >= 1, got {prefetch}.")
        if weights is not None:
            if len(weights) != len(stores):
                raise ValueError(
                    f"weights length ({len(weights)}) must match number of stores ({len(stores)})."
                )
            if any(w <= 0 for w in weights):
                raise ValueError("All weights must be positive.")
        if num_workers < 0:
            raise ValueError(f"num_workers must be >= 0, got {num_workers}.")

        self.stores = stores
        self.events_budget = events_budget
        self.token_budget = token_budget
        self.sample_budget = sample_budget
        self.sample_field = sample_field
        self.sample_ranges = sample_ranges
        self.sample_eligible = sample_eligible
        self.step_field = step_field
        self.episode_field = episode_field
        self.weight_mode = weight_mode
        self.seed = seed
        if context_for_batch is not None:
            if not callable(context_for_batch):
                raise TypeError("context_for_batch must be callable")
            if not accepts_context(transform):
                raise TypeError("A scheduled transform must accept *, context; compose forwards it to participating stages")
        self.context_for_batch = context_for_batch
        self.transform = transform
        self.index_field = index_field
        self._num_workers = num_workers
        if not isinstance(in_order, bool):
            raise TypeError("in_order must be a bool")
        self._in_order = in_order
        self._prefetch = prefetch
        self._weights: np.ndarray = (
            np.ones(len(stores)) if weights is None else np.asarray(weights, dtype=float)
        )
        self._entropy = int(seed) if seed is not None else SystemRandom().getrandbits(128)

        self._datasets: list = []
        self._ns: list[int] = []
        self._probs: np.ndarray = np.empty(0)
        self._runs: tuple[np.ndarray, ...] = ()
        try:
            self._resnapshot_stores()
            if num_workers > 0:
                self._start_workers()
        except BaseException:
            self.close()
            raise

    def refresh(
        self, *, stores: Datastore | list[Datastore] | None = None,
        weights: list[float] | None = None,
    ) -> None:
        """Refresh source indexes without restarting workers or dropping batches.

        Already submitted jobs keep their source snapshot and sampled context.
        Future jobs use the new snapshot; numbering continues in both delivery
        modes. Unchanged sources reuse their indexes and files. Old snapshots
        remain alive until their pending batches are consumed. Invalid replacement
        arguments leave the loader unchanged; a failure rebuilding or publishing
        the snapshot closes the loader and releases its snapshots.

        To replace the source mixture, provide both ``stores`` and positive
        ``weights``. Omit both to retain the mixture. Jobs already submitted
        keep their original source mixture as well as their original context.
        Call refresh and next_batch from the same consumer process, serially.
        """
        if self._closed:
            raise RuntimeError("DataLoader is closed")
        if (stores is None) != (weights is None):
            raise ValueError("Provide both stores and weights to replace the source mixture")
        if stores is not None:
            from mouse_core.data.datastore import Datastore as _DS
            stores = [stores] if isinstance(stores, _DS) else list(stores)
            if not stores or not all(isinstance(store, _DS) for store in stores):
                raise TypeError("stores must contain Datastore instances")
            new_weights = np.asarray(weights, dtype=float)
            if new_weights.shape != (len(stores),):
                raise ValueError("weights must match the number of stores")
            if not np.isfinite(new_weights).all() or (new_weights <= 0).any():
                raise ValueError("weights must be finite and positive")
            self.stores, self._weights = stores, new_weights.copy()
        try:
            self._resnapshot_stores()
            if self._pool is not None:
                self._pool.update_snapshot(self._snapshot_config(), keep_alive=self._snapshots)
        except BaseException:
            self.close()
            raise

    @property
    def resolved_seed(self) -> int:
        """Seed that reproduces this stream, including when no seed was supplied."""
        return self._entropy

    @property
    def next_batch_index(self) -> int | None:
        """Next ordered batch, or None when workers deliver batches out of order."""
        return self._next_k if self._in_order or not self._num_workers else None

    def next_batch(
        self,
    ) -> tuple[TensorDict, TensorDict]:
        """Return packed inputs and CPU objective tensors for the next batch."""
        if self._closed:
            raise RuntimeError("DataLoader is closed")
        if self._pool is None:
            context = None if self.context_for_batch is None else MappingProxyType(
                deepcopy(dict(self.context_for_batch(self._next_k))))
            item = _fetch_one_batch(self._snapshot_config(), self._entropy, self._next_k,
                                    self.transform, context=context)
        else:
            item = self._pool.next_batch()
        self._next_k += 1
        return item

    def close(self) -> None:
        """Stop workers, then release shared memory and owned snapshot files."""
        self._closed = True
        self._stop_workers()
        self._datasets = []
        for snapshot in self._snapshots:
            snapshot.close()
        self._snapshots.clear()

    @property
    def diagnostics(self) -> dict[str, int | float | None]:
        """Current snapshot storage and worker startup costs.

        Startup is None until all workers report readiness. Payload bytes are
        serialized size, not an estimate of reconstructed Python memory.
        """
        workers = self._last_worker_diagnostics if self._pool is None else {
            "worker_payload_bytes": self._pool.worker_payload_bytes,
            "worker_startup_seconds": self._pool.worker_startup_seconds,
        }
        return {"snapshot_bytes": sum(snapshot.bytes_written for snapshot in self._snapshots),
                "snapshot_seconds": self._snapshot_seconds, **workers}

    def __enter__(self) -> DataLoader:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __del__(self) -> None:
        if hasattr(self, "_pool"):
            self.close()

    def __repr__(self) -> str:
        store_info = ", ".join(
            f"{s.name or '?'}({n})" for s, n in zip(self.stores, self._ns)
        )
        return (
            f"DataLoader(stores=[{store_info}], events_budget={self.events_budget}, "
            f"token_budget={self.token_budget}, sample_budget={self.sample_budget}, "
            f"sample_field={self.sample_field!r}, seed={self.seed})"
        )

    def _snapshot_config(self) -> _SnapshotConfig:
        return _SnapshotConfig(
            datasets=tuple(self._datasets),
            ns=tuple(self._ns),
            probs=self._probs.copy(),
            events_budget=self.events_budget,
            token_budget=self.token_budget,
            sample_budget=self.sample_budget,
            index_field=self.index_field,
            sample_field=self.sample_field,
            runs=self._runs,
            checks=self._checks,
        )

    def _start_workers(self) -> None:
        build = partial(_fetch_snapshot_batch, entropy=self._entropy, transform=self.transform)
        self._pool = ProcessBatches(build, workers=self._num_workers,
                                    prefetch=self._prefetch, start=self._next_k,
                                    context_for_batch=self.context_for_batch, in_order=self._in_order,
                                    snapshot=self._snapshot_config(), keep_alive=self._snapshots)

    def _stop_workers(self) -> None:
        if self._pool is not None:
            self._last_worker_diagnostics = {
                "worker_payload_bytes": self._pool.worker_payload_bytes,
                "worker_startup_seconds": self._pool.worker_startup_seconds,
            }
            self._pool.close()
            self._pool = None

    def _resnapshot_stores(self) -> None:
        started = perf_counter()
        build = partial(_event_sample_ranges, sample_field=self.sample_field,
                        sample_ranges=self.sample_ranges, step_field=self.step_field,
                        episode_field=self.episode_field)
        indexes = [sample_index(store, build_ranges=lambda ds: build(ds=ds),
                    policy=(self.sample_field, self.sample_ranges, self.step_field, self.episode_field, self.index_field),
                    sample_eligible=self.sample_eligible)
                   for store in self.stores]
        snapshots = []
        try:
            if self._num_workers:
                for dataset, *_ in indexes:
                    snapshot = next((old for old in self._snapshots if old.matches(dataset)), None)
                    snapshots.append(snapshot if snapshot is not None else DatasetSnapshot(dataset))
            datasets = ([snapshot.dataset for snapshot in snapshots] if self._num_workers
                        else [item[0] for item in indexes])
        except BaseException:
            for snapshot in snapshots:
                if snapshot not in self._snapshots:
                    snapshot.close()
            raise
        previous, self._snapshots = self._snapshots, snapshots
        self._datasets = datasets
        # With workers, the pool owns each old snapshot until all jobs that can
        # reopen its files have been consumed. Unchanged owners may be shared
        # by multiple generations, so do not explicitly close them here.
        for snapshot in previous:
            if snapshot not in snapshots and self._pool is None:
                snapshot.close()
        self._snapshot_seconds = perf_counter() - started
        self._runs = tuple(item[1] for item in indexes)
        self._checks = tuple(item[2] for item in indexes)

        self._ns = [len(ds) if len(runs) else 0 for ds, runs in zip(self._datasets, self._runs)]

        w = self._weights.copy()
        ns = np.array(self._ns, dtype=float)
        if self.weight_mode == "per_event":
            w = w * ns
        else:
            w = w * (ns > 0)
        if w.sum() == 0:
            self._probs = np.ones(len(self.stores)) / len(self.stores)
        else:
            self._probs = w / w.sum()
