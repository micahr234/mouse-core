"""Role ownership and causal boundaries in the shared environment reader."""
import json
from copy import deepcopy

import pytest

from mouse_core.data import (
    EventLog, EnvironmentProtocol, environment_decisions, latest_environment_decision,
    validate_environment_events, record_environment_output,
)


def episode(*, indexed=True, ending='terminated'):
    rows = [
        (0, 'lifecycle', {'episode_start': True}),
        (0, 'action', {'action': None}),
        (0, 'observation', {'observation': 0}),
        (0, 'request', {'action_requested': True}),
        (1, 'action', {'action': 0}),
        (1, 'observation', {'observation': 3}),
        (1, 'reward', {'reward': 4.}),
        (1, 'lifecycle', {ending: True}),
    ]
    log = EventLog()
    for step, role, payload in rows:
        log.append(descriptors={'role': role}, payload=payload, episode_index=0, **({'step_index': step} if indexed else {}))
    return log


@pytest.mark.parametrize('indexed', [True, False])
@pytest.mark.parametrize('ending', ['terminated', 'truncated'])
def test_request_never_replaces_executed_action(indexed, ending):
    log = episode(indexed=indexed, ending=ending)
    before = log.events
    expected = list(environment_decisions(log))
    row = expected[-1]
    assert row['action'] == 0
    assert 'predictions' not in row
    assert before[3]['descriptors']['role'] == 'request'
    assert before[3]['payload'] == {'action_requested': True}
    assert 'confidence' not in row
    assert row['reward'] == 4. and row[ending] is True
    for source in (log, log.events, log.to_dataset(), log.to_store()[:]):
        validate_environment_events(source, require_complete=True)
        assert list(environment_decisions(source)) == expected
        assert latest_environment_decision(source) == row
    assert json.loads(row['events']) == before[4:]
    row['action'] = 99
    assert log.events == before


@pytest.mark.parametrize('role,payload', [
    ('observation', {'action_requested': True}),
    ('request', {'action_requested': True, 'observation': 1}),
    ('request', {'action_requested': 1}),
    ('observation', {'reward': 1}), ('observation', {'terminated': True}),
    ('action', {'action': 0, 'truncated': True}), ('prediction', {'action': 1}),
    ('lifecycle', {'action': 0}), ('reward', {'reward': 1, 'observation': 0}),
    ('environment', {'observation': 0}), ('agent', {'action': 0}),
    ('coordinator', {'episode_start': True}),
])
def test_cross_role_fields_and_old_provider_names_are_rejected(role, payload):
    rows = episode().events
    rows.insert(6, dict(descriptors={'role': role}, payload=payload, episode_index=0, step_index=1))
    with pytest.raises(ValueError):
        validate_environment_events(rows)


def test_a_request_requires_an_executed_action():
    rows = [r for r in episode() if r['descriptors']['role'] != 'action']
    with pytest.raises(ValueError, match='exactly one executed action'):
        validate_environment_events(rows)


def test_unindexed_custom_protocol_groups_reward_and_request_with_its_observation():
    protocol = EnvironmentProtocol(episode_start='start', terminated='done', truncated='limit')
    log = EventLog()
    log.event(descriptors={'role': 'lifecycle'}, payload={'start': True}, episode_index=0)
    record_environment_output(log, episode_index=0, protocol=protocol,
                              payload={'observation': 0, 'reward': 0., 'action_requested': True})
    log.event(descriptors={'role': 'action'}, episode_index=0, payload={'action': 1})
    record_environment_output(log, episode_index=0, protocol=protocol,
                              payload={'observation': 1, 'reward': 2., 'done': True})
    validate_environment_events(log, protocol=protocol, require_complete=True)
    first, second = environment_decisions(log, protocol=protocol)
    assert first['action_requested'] and second['action'] == 1
    assert second == latest_environment_decision(log, protocol=protocol)


def test_unindexed_empty_passive_observation_starts_a_new_step():
    log = EventLog()
    log.event(descriptors={'role': 'lifecycle'}, episode_index=0, payload={'episode_start': True})
    record_environment_output(log, episode_index=0, payload={'observation': 1})
    record_environment_output(log, episode_index=0, payload={'terminated': True})
    rows = list(environment_decisions(log))
    assert len(rows) == 2 and 'observation' not in rows[-1]
    assert rows[-1]['terminated']
    assert latest_environment_decision(log) == rows[-1]


@pytest.mark.parametrize('reward', [None, 0., 2.])
@pytest.mark.parametrize('requested', [None, False, True])
def test_output_writer_separates_requests_and_preserves_descriptors(reward, requested):
    log = EventLog()
    log.event(descriptors={'role': 'lifecycle'}, episode_index=0, step_index=0,
              payload={'episode_start': True})
    payload = {'observation': 7}
    if reward is not None:
        payload['reward'] = reward
    if requested is not None:
        payload['action_requested'] = requested
    descriptors = {'time': 1.25, 'stream': 'lake'}
    rows = record_environment_output(log, episode_index=0, step_index=0,
                                     descriptors=descriptors, payload=payload)
    roles = ['observation'] + ([] if reward is None else ['reward'])
    if requested is not None:
        roles.append('request')
    assert [r['descriptors']['role'] for r in rows] == roles
    assert rows[0]['payload'] == {'observation': 7}
    if requested is not None:
        assert rows[-1]['payload'] == {'action_requested': requested}
    assert all(r['descriptors'] == {**descriptors, 'role': role}
               for r, role in zip(rows, roles, strict=True))
    for source in (log, log.to_dataset(), log.to_store()[:]):
        row, = environment_decisions(source)
        assert row.get('action_requested') is requested
        assert row['observation'] == 7
    assert descriptors == {'time': 1.25, 'stream': 'lake'}
    assert payload.get('action_requested') is requested


@pytest.mark.parametrize('mutation', ['before_observation', 'duplicate', 'after_ending', 'reward_after_request'])
def test_requests_have_a_causal_position_in_the_step(mutation):
    rows = episode().events
    request = rows[3]
    if mutation == 'before_observation':
        rows.insert(2, rows.pop(3))
    elif mutation == 'duplicate':
        rows.insert(4, deepcopy(request))
    elif mutation == 'after_ending':
        rows.append({**request, 'step_index': 1})
    else:
        rows.insert(4, dict(episode_index=0, step_index=0,
                           descriptors={'role': 'reward'}, payload={'reward': 1.}))
    with pytest.raises(ValueError):
        validate_environment_events(rows)
