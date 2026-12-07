"""Read lifecycle, action, observation, reward, and request events."""
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
import json

from mouse_core.data.events import EventLog, EVENT_FIELDS, INDEX_FIELDS, _indices, _json, _descriptors


@dataclass(frozen=True)
class EnvironmentProtocol:
    """Explicit lifecycle field names; underscores have no special meaning."""

    episode_start: str = "episode_start"
    terminated: str = "terminated"
    truncated: str = "truncated"

    def __post_init__(self):
        names = (self.episode_start, self.terminated, self.truncated)
        reserved = {"episode_index", "step_index", "component", "environment_step",
                    "inner_terminated", "inner_truncated", "reward", "action_requested",
                    "events", "repeat_episode_start", "action", "observation"}
        if any(not isinstance(name, str) or not name or name in reserved for name in names):
            raise ValueError("Protocol field names must be nonempty, non-reserved strings")
        if len(set(names)) != len(names):
            raise ValueError("Protocol field names must be distinct")


_DEFAULT_PROTOCOL = EnvironmentProtocol()
_INDICES = {"episode_index", "step_index"}
_COORDINATION = _INDICES | {"component", "environment_step"}
_INNER_ENDINGS = {"inner_terminated", "inner_truncated"}
_DERIVED = {"events", "repeat_episode_start"}


def _coordination(protocol):
    return _COORDINATION | {protocol.episode_start, protocol.terminated, protocol.truncated}


def _endings(protocol):
    return _INNER_ENDINGS | {protocol.terminated, protocol.truncated}


def _results(protocol):
    return _endings(protocol) | {"reward", "action_requested"}


def _record(event, *, encoded_payload, normalized=False):
    if not {'descriptors', "payload"} <= set(event):
        raise ValueError("Expected descriptor/payload event records")
    payload, descriptors = event["payload"], event["descriptors"]
    if encoded_payload:
        if isinstance(payload, str):
            payload = json.loads(payload)
        if isinstance(descriptors, str):
            descriptors = json.loads(descriptors)
    if not isinstance(payload, Mapping):
        raise ValueError("Environment protocol payloads must be JSON objects")
    record = {key: value for key, value in event.items() if key not in INDEX_FIELDS or value is not None}
    if normalized:
        return record
    return json.loads(_json({**record, "descriptors": _descriptors(descriptors), "payload": payload}))


def _validate_environment_payload(payload, *, protocol=_DEFAULT_PROTOCOL):
    if set(payload) & (_coordination(protocol) | _DERIVED | {"action", "reward", "action_requested"}):
        raise ValueError("Observation cannot supply lifecycle, reward, action or request fields")
    for name in _INNER_ENDINGS:
        if name in payload and type(payload[name]) is not bool:
            raise ValueError(f"{name} must be boolean when present")


def _validate_lifecycle_payload(payload, *, protocol=_DEFAULT_PROTOCOL):
    if set(payload) & (_INDICES | _INNER_ENDINGS | _DERIVED | {"action", "observation", "reward", "action_requested"}):
        raise ValueError("Lifecycle cannot supply observations, rewards or actions")
    for name in (protocol.episode_start, protocol.terminated, protocol.truncated):
        if name in payload and type(payload[name]) is not bool:
            raise ValueError(f"{name} must be boolean when present")


def _validate_action_payload(payload, *, protocol=_DEFAULT_PROTOCOL):
    if "action" not in payload:
        raise ValueError("Action event must contain action (null only on reset)")
    if set(payload) & (_coordination(protocol) | _results(protocol) | _DERIVED | {"observation"}):
        raise ValueError("Action cannot supply lifecycle or environment fields")


def _headers(event):
    indices = _indices({key: event[key] for key in INDEX_FIELDS if key in event})
    if "episode_index" not in indices:
        raise ValueError("Environment events require top-level episode_index")
    return indices


def _environment_output_records(*, payload, descriptors, protocol, indices):
    """Split one result into the ordered records shared by both writers."""
    descriptors = _descriptors({} if descriptors is None else descriptors)
    observation = {k: v for k, v in payload.items()
                   if k not in {"reward", "action_requested", protocol.terminated, protocol.truncated}
                   and not (k in _INNER_ENDINGS and "reward" in payload)}
    yield dict(descriptors={**descriptors, "role": "observation"}, payload=observation, **indices)
    if "reward" in payload:
        yield dict(descriptors={**descriptors, "role": "reward"}, payload={"reward": payload["reward"]}, **indices)
    trailing = {k: v for k, v in payload.items() if k in _INNER_ENDINGS}
    if "reward" in payload and trailing:
        yield dict(descriptors={**descriptors, "role": "observation"}, payload=trailing, **indices)
    if "action_requested" in payload:
        yield dict(descriptors={**descriptors, "role": "request"},
                   payload={"action_requested": payload["action_requested"]}, **indices)
    ending = {name: payload[name] for name in (protocol.terminated, protocol.truncated) if name in payload}
    if ending:
        yield dict(descriptors={**descriptors, "role": "lifecycle"}, payload=ending, **indices)


def append_environment_output(log, *, payload, descriptors=None, protocol=_DEFAULT_PROTOCOL, **indices):
    """Append owned Gym-result records without creating returned event copies."""
    for record in _environment_output_records(payload=payload, descriptors=descriptors,
                                               protocol=protocol, indices=indices):
        log.append(**record)


def record_environment_output(log, *, payload, descriptors=None, protocol=_DEFAULT_PROTOCOL, **indices):
    """Append Gym-result records and return independent snapshots of those rows.

    Inner episode endings are observable task state; outer endings belong to
    lifecycle. Use append_environment_output when no returned rows are needed.
    """
    return [log.event(**record) for record in _environment_output_records(
        payload=payload, descriptors=descriptors, protocol=protocol, indices=indices)]


def _packet_json(packet, *, payload_json=None):
    if payload_json is not None:
        return "[" + ",".join(
            "{" + ",".join(json.dumps(key) + ":" + (
                encoded[1] if key == "payload" else encoded[0] if key == "descriptors" else
                json.dumps(event[key], separators=(",", ":"), allow_nan=False)
            ) for key in EVENT_FIELDS + INDEX_FIELDS if key in event) + "}"
            for event, encoded in zip(packet, payload_json, strict=True)
        ) + "]"
    return json.dumps(
        [{key: event[key] for key in EVENT_FIELDS + INDEX_FIELDS if key in event} for event in packet],
        separators=(",", ":"), allow_nan=False,
    )


def _step_packets(events, *, protocol=_DEFAULT_PROTOCOL, normalized=False):
    """Group explicit steps; reuse normalization only for internally owned records."""
    owned = isinstance(events, EventLog)
    normalized = normalized or owned
    sources = (record[0] for record in events._records) if owned else events
    packet, headers, has_observation = [], None, False
    for source in sources:
        event = _record(source, encoded_payload=not normalized, normalized=normalized)
        if event['descriptors'].get('role') not in ('lifecycle', 'action', 'observation', 'reward', 'request'):
            raise ValueError('Environment protocol requires lifecycle, action, observation, reward or request roles')
        current = _headers(event)
        explicit = headers is not None and ("step_index" in current or "step_index" in headers)
        boundary = packet and headers is not None and (
            current != headers if explicit else
            current["episode_index"] != headers["episode_index"] or (
                has_observation and (
                    event['descriptors']['role'] == "action"
                    or event['descriptors']['role'] == "observation" and (not event["payload"] or not set(event["payload"]) <= _INNER_ENDINGS)
                    or event['descriptors']['role'] == "lifecycle" and not any(
                        k in event["payload"] for k in (protocol.terminated, protocol.truncated)
                    )
                )
            )
        )
        if boundary:
            yield packet
            packet, has_observation = [], False
        headers = current
        packet.append(event)
        has_observation |= event['descriptors']['role'] == "observation"
    if packet:
        yield packet


def _read_step(packet, previous, *, protocol):
    headers = _headers(packet[0])
    row, action = dict(headers), None
    seen_observation = seen_reward = seen_action = seen_ending = seen_request = False
    source_fields, projected = set(headers), {}
    for event in packet:
        if _headers(event) != headers:
            raise ValueError("All step sampling indices must match")
        role, payload = event['descriptors']['role'], event["payload"]
        if role == "lifecycle":
            _validate_lifecycle_payload(payload, protocol=protocol)
            if payload.get(protocol.episode_start, False) and (seen_observation or seen_action):
                raise ValueError("Lifecycle episode start must precede actions and observations")
            ending = any(name in payload for name in (protocol.terminated, protocol.truncated))
            if ending and not seen_observation:
                raise ValueError("Lifecycle ending must follow the observation")
            if not ending and (seen_action or seen_observation):
                raise ValueError("Lifecycle metadata must precede actions and observations")
            seen_ending |= ending
        elif role == "action":
            _validate_action_payload(payload, protocol=protocol)
            if seen_action or seen_observation:
                raise ValueError("A step can contain only one action before the observation")
            seen_action, action = True, payload.get("action")
        elif role == "observation":
            _validate_environment_payload(payload, protocol=protocol)
            if seen_ending or seen_request:
                raise ValueError("Observation cannot follow request or lifecycle ending")
            seen_observation = True
        elif role == "reward":
            if not seen_observation or seen_reward or seen_ending or seen_request:
                raise ValueError("One reward must follow the observation and precede lifecycle ending")
            if set(payload) - {"reward", "time"} or type(payload.get("reward")) not in (int, float):
                raise ValueError("Reward must be finite numeric data in a reward event")
            seen_reward = True
        elif role == "request":
            if not seen_observation or seen_request or seen_ending:
                raise ValueError("One request must follow the observation and reward, before lifecycle ending")
            if set(payload) - {"action_requested", "time"} or type(payload.get("action_requested")) is not bool:
                raise ValueError("Request must contain boolean action_requested and no observation or action fields")
            seen_request = True
        else:
            raise ValueError("Environment protocol requires lifecycle, action, observation, reward or request roles")
        if (source_fields & set(payload)) - {"time"}:
            raise ValueError("Source fields collide within a step")
        source_fields.update(payload)
        row.update(payload)
        overlays = {k: v for k, v in event.items() if k not in EVENT_FIELDS + INDEX_FIELDS}
        if set(overlays) & (source_fields | _coordination(protocol) | _results(protocol) | _DERIVED | {"action"}):
            raise ValueError("Event overlays cannot replace observation or derived fields")
        if role == "observation":
            projected.update(overlays)
    if set(projected) & source_fields:
        raise ValueError("Event overlays cannot replace observation or derived fields")
    row.update(projected)
    if not seen_observation:
        return None
    new_episode = previous is None or headers["episode_index"] != previous["episode_index"]
    ended = any(row.get(name, False) for name in _endings(protocol))
    if row.get("action_requested", False) and ended:
        raise ValueError("An ended episode cannot request an action")
    if new_episode:
        if action is not None or not row.get(protocol.episode_start, False):
            raise ValueError(f"An episode must begin with {protocol.episode_start}=True and no executed action")
        if previous is not None and (headers["episode_index"] <= previous["episode_index"] or not (
            previous.get(protocol.terminated, False) or previous.get(protocol.truncated, False)
        )):
            raise ValueError("Cannot start a new episode before the previous episode ends")
    else:
        assert previous is not None
        if row.get(protocol.episode_start, False) or previous.get(protocol.terminated, False) or previous.get(protocol.truncated, False):
            raise ValueError("Episode reset and ending flags do not match event order")
        if previous.get("action_requested", False) != (action is not None):
            raise ValueError("An action request must receive exactly one executed action")
        if "step_index" in headers and headers["step_index"] <= previous.get("step_index", -1):
            raise ValueError("Step indices must increase within an episode")
    return row


def _environment_steps(events, *, require_complete=False, protocol=_DEFAULT_PROTOCOL):
    previous, pending = None, False
    for packet in _step_packets(events, protocol=protocol):
        if pending:
            raise ValueError("An unfinished step must finish with an observation")
        row = _read_step(packet, previous, protocol=protocol)
        if row is None:
            pending = True
            continue
        previous = row
        yield row, packet
    if require_complete and (previous is None or pending or not (
        previous.get(protocol.terminated, False) or previous.get(protocol.truncated, False)
    )):
        raise ValueError("Replay ends with an incomplete episode")


def validate_environment_events(events, *, require_complete=False, protocol=_DEFAULT_PROTOCOL):
    for _ in _environment_steps(events, require_complete=require_complete, protocol=protocol):
        pass


def environment_decisions(events, *, protocol=_DEFAULT_PROTOCOL):
    """Read completed environment steps with explicit requests and executed actions."""
    for row, packet in _environment_steps(events, protocol=protocol):
        row["events"] = _packet_json(packet)
        yield deepcopy(row)


def _latest_environment_step(log, *, protocol=_DEFAULT_PROTOCOL):
    if not len(log):
        raise ValueError("The log has no completed environment observation")
    # Locate at most two complete indexed steps. Each step can contain multiple
    # event rows, so a fixed event-count tail would truncate valid packets.
    normalized = isinstance(log, EventLog)
    reverse, markers = [], []
    for offset in range(1, len(log) + 1):
        source = log._records[-offset][0] if normalized else log[-offset]
        event = _record(source, encoded_payload=not normalized, normalized=normalized)
        marker = tuple(_headers(event).items())
        if "step_index" not in event:
            reverse = []
            break
        if marker not in markers:
            if len(markers) == 2:
                break
            markers.append(marker)
        reverse.append(event)
    if reverse:
        # Each tail record was normalized above, including records from raw streams.
        packets = list(_step_packets(reversed(reverse), protocol=protocol, normalized=True))
        previous = None
        if len(packets) > 1:
            # The preceding packet may be mid-episode. Validate its fields while
            # supplying the request that explains its recorded action.
            first = packets[0]
            baseline = dict(_headers(first[0]), action_requested=any(
                e['descriptors']['role'] == 'action' and e['payload'].get('action') is not None for e in first))
            if any(e['descriptors']['role'] == 'lifecycle' and e['payload'].get(protocol.episode_start) for e in first):
                baseline = None
            else:
                baseline.pop('step_index', None)
            previous = _read_step(first, baseline, protocol=protocol)
        packet = packets[-1]
        row = _read_step(packet, previous, protocol=protocol)
    else:
        steps = list(_environment_steps(log, protocol=protocol))
        if not steps:
            raise ValueError("The latest step is not an environment observation")
        row, packet = steps[-1]
        if sum(len(p) for _, p in steps) != len(log):
            row = None
    if row is None:
        raise ValueError("The latest step is not an environment observation")
    encoded = [(descriptors, payload) for _, descriptors, payload in log._records[-len(packet):]] if normalized else None
    return row, packet, encoded


def validate_latest_environment_step(log, *, protocol=_DEFAULT_PROTOCOL):
    _latest_environment_step(log, protocol=protocol)


def latest_environment_packet(log, *, protocol=_DEFAULT_PROTOCOL):
    _, packet, encoded = _latest_environment_step(log, protocol=protocol)
    return _packet_json(packet, payload_json=encoded)


def latest_environment_decision(log, *, protocol=_DEFAULT_PROTOCOL):
    row, packet, encoded = _latest_environment_step(log, protocol=protocol)
    row['events'] = _packet_json(packet, payload_json=encoded)
    return deepcopy(row)


class EventTransform:
    """Encode read-only observation views with an explicitly selected decoder."""
    def __init__(self, *, encode, decode=environment_decisions):
        self.encode = encode
        self.decode = decode

    def __call__(self, events):
        return [self.encode(fields) for fields in self.decode(events)]

    def reseed(self, *, generation):
        for stage in (self.decode, self.encode):
            reseed = getattr(stage, 'reseed', None)
            if callable(reseed):
                reseed(generation=generation)
