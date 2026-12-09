"""Generic ordered event recording."""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
import json
from typing import Any, SupportsIndex, overload

from datasets import Dataset, Features, Value


def _plain(value) -> Any:
    """JSON-compatible copy, preserving vector shapes including length one."""
    if type(value) in (str, int, float, bool, type(None)):
        return value
    if isinstance(value, Mapping):
        if any(not isinstance(k, (str, int)) for k in value) or len({str(k) for k in value}) != len(value):
            raise TypeError("Event object keys must have distinct JSON string representations")
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(v) for v in value]
    if hasattr(value, "tolist"):
        return _plain(value.tolist())
    return deepcopy(value)


def _json(value):
    return json.dumps(_plain(value), separators=(",", ":"), allow_nan=False)


INDEX_FIELDS = ("episode_index", "step_index")
EVENT_FIELDS = ('tags', "payload")


def _indices(values):
    """Validate optional sampling metadata without interpreting event payloads."""
    if not set(values) <= set(INDEX_FIELDS):
        raise ValueError("Sampling metadata supports only episode_index and step_index")
    indices = {}
    for key, value in values.items():
        if value is None:
            continue
        # Native integers already have the persisted JSON representation. Keep
        # normalization for numpy scalars and other supported input wrappers.
        # Very large integers still pass through JSON so its configured digit
        # conversion limit is enforced just as it is for other event fields.
        if type(value) is not int or value.bit_length() > 1024:
            value = json.loads(_json(value))
        if type(value) is not int or value < 0:
            raise ValueError(f"{key} must be a nonnegative integer")
        indices[key] = value
    return indices


def _dataset(events):
    fields = {}
    fields.update({key: Value("int64") for key in INDEX_FIELDS
                   if any(key in event for event in events)})
    fields.update({key: Value("string") for key in EVENT_FIELDS})
    columns = {key: [event.get(key) for event in events] for key in fields}
    return Dataset.from_dict(columns, features=Features(fields))


def _tag_json(value):
    """Tags are dataset-defined JSON objects; no tag is universal."""
    if not isinstance(value, Mapping) or any(not isinstance(k, str) or not k for k in value):
        raise ValueError("tags must be a JSON object with nonempty string keys")
    return _json(value)


def _tags(value):
    return json.loads(_tag_json(value))


class EventLog:
    """Ordered tag/payload records with optional sampling indices.

    Tags may be empty or contain dataset-specific context. This generic
    logger requires no role, time, domain, owner, or environment protocol.
    Both tags and payloads are owned snapshots and cached as finite JSON.
    """
    def __init__(self, *, name: str | None = None):
        self.name = name
        self._records: list[tuple[dict, str, str]] = []

    def __len__(self):
        return len(self._records)

    @overload
    def __getitem__(self, index: slice) -> list[dict]: ...

    @overload
    def __getitem__(self, index: SupportsIndex) -> dict: ...

    def __getitem__(self, index):
        if isinstance(index, slice):
            return deepcopy([entry[0] for entry in self._records[index]])
        return deepcopy(self._records[index][0])

    @property
    def events(self):
        return deepcopy([entry[0] for entry in self._records])

    @property
    def last_event(self):
        return self[-1]

    def _append(self, *, tags, payload, **indices):
        headers = _indices(indices)
        tag_json, payload_json = _tag_json(tags), _json(payload)
        tags = json.loads(tag_json)
        event = {**headers, "tags": tags, "payload": json.loads(payload_json)}
        self._records.append((event, tag_json, payload_json))
        return event

    def append(self, *, tags, payload, **indices) -> None:
        """Append an owned snapshot without constructing a returned copy."""
        self._append(tags=tags, payload=payload, **indices)

    def event(self, *, tags, payload, **indices):
        """Append and return a snapshot with explicit tags and payload."""
        return deepcopy(self._append(tags=tags, payload=payload, **indices))

    def to_dataset(self):
        return _dataset([{**event, "tags": tags, "payload": payload}
                         for event, tags, payload in self._records])

    @classmethod
    def from_dataset(cls, dataset, *, name=None):
        if hasattr(dataset, "column_names") and not set(EVENT_FIELDS) <= set(dataset.column_names) <= set(EVENT_FIELDS + INDEX_FIELDS):
            raise ValueError("Expected tag/payload event records with JSON-encoded objects")
        log = cls(name=name)
        for record in dataset:
            if not set(EVENT_FIELDS) <= set(record) <= set(EVENT_FIELDS + INDEX_FIELDS) or not all(isinstance(record[k], str) for k in EVENT_FIELDS):
                raise ValueError("Expected tag/payload event records with JSON-encoded objects")
            log.append(tags=json.loads(record["tags"]), payload=json.loads(record["payload"]),
                       **{key: value for key, value in record.items() if key not in EVENT_FIELDS})
        return log

    def to_store(self):
        """Store source records without interpreting their contents."""
        from mouse_core.data.datastore import Datastore
        store = Datastore(name=self.name)
        store.extend_event_log(self)
        return store
