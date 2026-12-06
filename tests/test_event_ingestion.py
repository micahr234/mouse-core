"""Owned recording, validation-only readers, and atomic event transfers."""
from mouse_core.data import record_environment_output
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from mouse_core.data import (
    Datastore, EventLog, environment_decisions, latest_environment_decision,
    latest_environment_packet, validate_environment_events,
    validate_latest_environment_step,
)


def episode():
    log = EventLog()
    log.append(descriptors={'role': 'lifecycle'}, episode_index=0, step_index=0,
               payload={'episode_start': True})
    record_environment_output(log,  episode_index=0, step_index=0,
               payload={'observation': [0.], 'info': {'map': ['SFG'], 'q_star': [1., 0.]},
                        'action_requested': True})
    log.append(descriptors={'role': 'action'}, episode_index=0, step_index=1,
               payload={'action': 0, 'note': 'quoted " and newline\n'})
    record_environment_output(log,  episode_index=0, step_index=1,
               payload={'observation': [1.], 'reward': 1., 'terminated': True})
    return log


def test_append_owns_nested_payload_and_cached_export():
    values = np.array([1., 2.])
    payload = {'vector': values, 'nested': {'pair': (True, None)}}
    log = EventLog()
    assert log.append(descriptors={'role': 'sensor'}, payload=payload) is None
    values[0] = 9.
    payload['nested']['pair'] = ('changed',)
    log.events[0]['payload']['vector'][1] = 8.
    expected = {'vector': [1., 2.], 'nested': {'pair': [True, None]}}
    assert log[0]['payload'] == expected
    assert json.loads(log.to_dataset()[0]['payload']) == expected
    assert json.loads(log.to_store()[0][0]['payload']) == expected


@pytest.mark.parametrize('invalid', [
    {'descriptors': ''}, {'payload': {'bad': float('nan')}}, {'step_index': -1},
])
def test_failed_append_keeps_export_aligned(invalid):
    log = EventLog()
    log.append(descriptors={'role': 'sensor'}, payload={'value': 1})
    with pytest.raises(ValueError):
        log.append(**{'descriptors': {'role': 'sensor'}, 'payload': {}, **invalid})
    log.append(descriptors={'role': 'sensor'}, payload={'value': 2})
    assert [json.loads(row['payload']) for row in log.to_dataset().to_list()] == [
        {'value': 1}, {'value': 2},
    ]


@pytest.mark.parametrize('source', ['log', 'raw', 'encoded'])
def test_validation_and_packet_match_complete_decoded_source(source):
    log = episode()
    events = {'log': log, 'raw': log.events, 'encoded': log.to_dataset().to_list()}[source]
    expected = list(environment_decisions(log))[-1]
    assert validate_environment_events(events, require_complete=True) is None
    assert validate_latest_environment_step(events) is None
    assert latest_environment_packet(events) == expected['events']
    assert latest_environment_decision(events) == expected


@pytest.mark.parametrize('count', [0, 1, 2, 3])
def test_complete_validation_rejects_empty_or_unfinished_episode(count):
    events = episode().events[:count]
    validate_environment_events(events)
    with pytest.raises(ValueError, match='incomplete episode'):
        validate_environment_events(events, require_complete=True)


@pytest.mark.parametrize('mutation', ['missing_agent', 'wrong_index', 'bad_flag', 'collision'])
def test_validation_only_rejects_same_protocol_errors_as_decoding(mutation):
    events = episode().events
    if mutation == 'missing_agent':
        events.pop(3)
    elif mutation == 'wrong_index':
        events[3]['step_index'] = 99
    elif mutation == 'bad_flag':
        events[-1]['payload']['terminated'] = 'yes'
    else:
        events[3]['payload']['observation'] = 9
    with pytest.raises(ValueError):
        list(environment_decisions(events))
    with pytest.raises(ValueError):
        validate_environment_events(events, require_complete=True)
    with pytest.raises(ValueError):
        validate_latest_environment_step(events)


def test_owned_log_transfer_remaps_only_episode_header_without_aliasing():
    log = episode()
    original = log.to_dataset().to_list()
    store = Datastore()
    store.extend_event_log(log, episode_index=np.int64(7))
    expected = [{**event, 'episode_index': 7} for event in original]
    assert store[:] == expected
    assert log.to_dataset().to_list() == original
    log.events[4]['payload']['observation'][0] = 99
    store[:][-1]['payload'] = '{}'
    log.append(descriptors={'role': 'sensor'}, payload={'new': True})
    assert store[:] == expected
    assert type(store[0][0]['episode_index']) is int


@pytest.mark.parametrize('index', [-1, True, 1.5, float('nan')])
def test_invalid_transfer_remap_does_not_append(index):
    store = episode().to_store()
    original = store[:]
    with pytest.raises(ValueError):
        store.extend_event_log(episode(), episode_index=index)
    assert store[:] == original


@pytest.mark.parametrize('failure', ['invalid_record', 'iterator_exception'])
def test_raw_batch_failure_rolls_back_all_new_events(failure):
    store = episode().to_store()
    original = store[:]

    def records():
        yield {'descriptors': {'role': 'sensor'}, 'payload': [1]}
        if failure == 'iterator_exception':
            raise RuntimeError('source failed')
        yield {'descriptors': '', 'payload': [2]}

    with pytest.raises((ValueError, RuntimeError)):
        store.extend(records())
    assert store[:] == original


def test_raw_and_owned_batches_preserve_arbitrary_json_payloads():
    log = EventLog()
    payloads = ['{"value":2}', None, [1], {3: np.array([4.])}, False]
    for payload in payloads:
        log.append(descriptors={'role': 'sensor'}, payload=payload)
    raw = Datastore()
    raw.extend(iter(log.events))
    owned = Datastore()
    owned.extend_event_log(log)
    assert raw[:] == owned[:] == log.to_dataset().to_list()
    assert EventLog.from_dataset(owned.to_dataset()).events == log.events


def test_provider_subclass_keeps_existing_decode_and_persistence_normalization():
    class Provider(str):
        def __eq__(self, other):
            return False

        __hash__ = str.__hash__

        def __str__(self):
            return 'persisted-provider'

    log = EventLog()
    log.append(descriptors={'role': Provider('lifecycle')}, episode_index=0,
               payload={'episode_start': True})
    log.append(descriptors={'role': Provider('observation')}, episode_index=0, payload={})
    log.append(descriptors={'role': Provider('lifecycle')}, episode_index=0, payload={'terminated': True})
    validate_environment_events(log, require_complete=True)
    validate_latest_environment_step(log)
    assert json.loads(latest_environment_packet(log))[-1]['descriptors']['role'] == 'lifecycle'
    persisted = log.to_dataset().to_list()
    assert log.to_store()[:] == persisted


def test_owned_transfer_uses_cached_descriptor_json():
    log = EventLog()
    log.append(descriptors={'instrument': {'serial': 2}}, payload=[2])
    store = Datastore()
    store.extend_event_log(log)
    assert EventLog.from_dataset(store.to_dataset()).events == log.events


def test_concurrent_appends_return_their_own_snapshot_and_preserve_encodings():
    log = EventLog()

    def produce(worker):
        for index in range(100):
            payload = {'worker': worker, 'values': [index, index + 1]}
            if index % 2:
                result = log.event(descriptors={'role': 'sensor'}, payload=payload)
                assert result['payload'] == payload
                result['payload']['values'][0] = -1
            else:
                log.append(descriptors={'role': 'sensor'}, payload=payload)
            payload['values'][0] = -2

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(produce, range(4)))
    events = log.events
    persisted = log.to_store()[:]
    assert len(events) == len(persisted) == 400
    assert [event['payload'] for event in events] == [
        json.loads(event['payload']) for event in persisted
    ]
    assert {(event['payload']['worker'], tuple(event['payload']['values'])) for event in events} == {
        (worker, (index, index + 1)) for worker in range(4) for index in range(100)
    }


@pytest.mark.parametrize('payload', [
    {'observation': [1., 2.], 'action_requested': True},
    {'observation': [1., 2.], 'reward': 0., 'action_requested': False},
    {'observation': [1., 2.], 'reward': 1., 'inner_terminated': True},
    {'observation': [1., 2.], 'reward': 1., 'truncated': True},
])
def test_append_environment_output_matches_recording_without_returned_copies(payload, monkeypatch):
    from mouse_core.data import append_environment_output
    descriptors = {'stream': {'name': 'lake'}, 'time': 2.5}
    reference, appended = EventLog(), EventLog()
    returned = record_environment_output(reference, descriptors=descriptors, payload=payload,
                                         episode_index=0, step_index=0)
    expected = reference.to_dataset().to_list()

    def unwanted_copy(*args, **kwargs):
        raise AssertionError('Append-only recording must not request returned event snapshots')

    monkeypatch.setattr(EventLog, 'event', unwanted_copy)
    assert append_environment_output(appended, descriptors=descriptors, payload=payload,
                                     episode_index=0, step_index=0) is None
    payload['observation'][0] = 99.
    descriptors['stream']['name'] = 'changed'
    returned[0]['payload']['observation'][0] = 88.
    assert appended.to_dataset().to_list() == reference.to_dataset().to_list() == expected


def test_owned_latest_step_does_not_repeat_json_normalization(monkeypatch):
    import mouse_core.data.event_transform as module
    log = episode()
    expected = latest_environment_decision(log)

    def repeated_normalization(*args, **kwargs):
        raise AssertionError('Owned records are already normalized on append')

    monkeypatch.setattr(module, '_json', repeated_normalization)
    monkeypatch.setattr(module, '_descriptors', repeated_normalization)
    validate_latest_environment_step(log)
    assert latest_environment_decision(log) == expected
    assert latest_environment_packet(log) == expected['events']


@pytest.mark.parametrize('mutation', ['missing_action', 'wrong_index', 'bad_flag', 'collision'])
def test_owned_latest_step_still_validates_protocol(mutation):
    events = episode().events
    if mutation == 'missing_action':
        del events[3]
    elif mutation == 'wrong_index':
        events[3]['step_index'] = 99
    elif mutation == 'bad_flag':
        events[-1]['payload']['terminated'] = 'yes'
    else:
        events[3]['payload']['observation'] = 9
    owned = EventLog()
    for event in events:
        owned.append(**event)
    with pytest.raises(ValueError):
        validate_latest_environment_step(owned)
