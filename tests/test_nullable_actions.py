"""A nullable stored action becomes a NaN only at the tensor boundary."""
from mouse_core.data import record_environment_output

from tests._prediction_layout import fixture_head_steps

from functools import partial
from tests._event_fixtures import encode_measurement

import copy
import json
from typing import Any

import numpy as np
import pytest
import torch
from datasets import load_from_disk

from mouse_core.data import (
    Augmenter,
    DataLoader,
    Datastore,
    EventLog,
    EventTransform,
    Tokenizer,
    environment_decisions,
    pack_token_batch,
)
from tests._sampling_policies import environment_episode_ranges
from mouse_core.objectives import (
    DqnObjective,
    GrpoObjective,
    PpoObjective,
    boundary_discount,
)
from tests._token_batch_helpers import IntIdTokenizer


def tokenizer(*fields):
    return Tokenizer(
        tokenizers={"default": IntIdTokenizer()},
        input_fields=[{'descriptors': {'role': "sensor"}, "type": "text", "format": "1", "head_output": "all"}],
        objective_fields=[{"input_field": key} for key in fields],
    )


@pytest.mark.parametrize("actions", [[None, 0, None, 2], [None, None], [0, 2]])
def test_only_packing_converts_missing_actions_to_nan(actions):
    rows = [{"action": action, "reward": 0.0} for action in actions]
    steps = [encode_measurement(tokenizer("action", "reward"), row) for row in rows]
    inputs, data = pack_token_batch(steps=steps)
    assert data["action"].dtype == torch.float64
    torch.testing.assert_close(data["action"], torch.tensor([float("nan") if a is None else a for a in actions], dtype=torch.float64), equal_nan=True)
    assert "action_executed" not in data
    assert (~torch.isnan(data["action"])).tolist() == [a is not None for a in actions]
    assert [row["action"] for row in rows] == actions
    assert [step.objective_fields["action"] for step in steps] == actions
    assert all("action_executed" not in step.objective_fields for step in steps)


@pytest.mark.parametrize("row", [{}, {"action": None, "reward": None}])
def test_missing_action_and_null_reward_are_still_errors(row):
    with pytest.raises(KeyError):
        encode_measurement(tokenizer("action", "reward"), row)


def test_missing_packed_action_is_not_treated_as_explicit_none():
    tok = tokenizer("action")
    steps = [encode_measurement(tok, {"action": None}), encode_measurement(tok, {"action": 0})]
    del steps[1].objective_fields["action"]
    with pytest.raises(KeyError, match="action"):
        pack_token_batch(steps=steps)


def test_stored_mask_is_rejected_in_favor_of_nullable_action():
    step = encode_measurement(tokenizer("action", "action_executed"),
        {"action": 0, "action_executed": False}
    )
    with pytest.raises(ValueError, match="not supported"):
        pack_token_batch(steps=[step])


def test_augmentation_preserves_none_and_permutates_reset_value_targets():
    augmenter = Augmenter(
        seed=12,
        seed_field="episode_index",
        fields=[
            {
                "type": "discrete_permute",
                "input_field": "action",
                "input_vector_field": "q",
                "vocab_size": 4,
            }
        ],
    )
    row = {"action": None, "q": [1.0, 3.0, 5.0, 7.0], "episode_index": 0}
    before = copy.deepcopy(row)
    reset = augmenter(row)
    assert reset["action"] is None
    for action, value in enumerate(row["q"]):
        actual = augmenter({**row, "action": action})
        assert reset["q"][actual["action"]] == value
        np.testing.assert_array_equal(reset["q"], actual["q"])
    assert row == before


def reset_stream():
    log = EventLog()
    for episode in range(2):
        log.event(descriptors={'role': 'lifecycle'}, episode_index=episode, payload={
            'episode_start': True,
        })
        record_environment_output(log,  episode_index=episode, payload={
            'terminated': False,
            'truncated': False,
            "action_requested": True,
        })
        log.event(descriptors={'role': 'lifecycle'}, episode_index=episode, payload={
        })
        log.event(descriptors={'role': 'action'}, episode_index=episode, payload={
            'action': 0,
        })
        record_environment_output(log,  episode_index=episode, payload={
            'terminated': False,
            'truncated': False,
        })
        log.event(descriptors={'role': 'lifecycle'}, episode_index=episode, payload={
        })
        record_environment_output(log,  episode_index=episode, payload={
            'terminated': False,
            'truncated': False,
            "action_requested": True,
        })
        log.event(descriptors={'role': 'lifecycle'}, episode_index=episode, payload={
        })
        log.event(descriptors={'role': 'action'}, episode_index=episode, payload={
            'action': 1,
        })
        record_environment_output(log,  episode_index=episode, payload={
            'terminated': True,
            'truncated': False,
        })
    return log.to_store()


def test_resets_persist_without_null_agent_events(tmp_path):
    store = reset_stream()
    store.to_dataset().save_to_disk(str(tmp_path / "replay"))
    reloaded = Datastore()
    reloaded.from_dataset(ds=load_from_disk(str(tmp_path / "replay")))
    assert [r.get('action') for r in list(environment_decisions(reloaded[:]))] == [None, 0, None, 1] * 2
    actions = [json.loads(e['payload'])['action'] for e in reloaded[:] if json.loads(e['descriptors'])['role'] == 'action']
    assert actions == [0,1]*2
    assert 'action' not in reloaded.to_dataset().column_names


@pytest.mark.parametrize("workers", [0, 2])
def test_dataloader_derives_masks_without_mutating_replay(workers):
    store = reset_stream()
    before = store[:]
    loader = DataLoader(
        stores=store, sample_ranges=environment_episode_ranges, events_budget=16,
         transform=EventTransform(encode=partial(encode_measurement, Tokenizer(
            tokenizers={"default": IntIdTokenizer()}, input_fields=[{'descriptors': {'role': "sensor"}, "type": "text", "format": "1", "head_output": "all"}],
            objective_fields=[{"input_field": "action", "missing_value": None}]))), num_workers=workers, seed=4,
    )
    try:
        inputs, data = loader.next_batch()
        torch.testing.assert_close(data["action"], torch.tensor([float("nan"), 0., float("nan"), 1.], dtype=torch.float64), equal_nan=True)
        assert (~torch.isnan(data["action"])).tolist() == [False, True, False, True]
        assert store[:] == before
    finally:
        loader.close()


@pytest.mark.parametrize("algorithm", ["dqn", "grpo", "ppo"])
def test_nullable_rows_through_objective_ignore_automatic_decisions(algorithm):
    rows = [
        dict(
            action=action,
            reward=reward,
            terminated=i == 4,
            truncated=False,
            old_log_prob=-0.7 if action is not None else float("nan"),
            advantage=1.0 if action is not None else float("nan"),
        )
        for i, (action, reward) in enumerate(
            zip([None, 0, None, 1, 0], [0.0, 2.0, 7.0, 3.0, 4.0])
        )
    ]
    tok = tokenizer(*rows[0])
    inputs, data = pack_token_batch(
        steps=[encode_measurement(tok, row) for row in rows]
    )
    groups = data["sequence_ids"]
    predictions = torch.tensor(
        [[1.0, 2.0], [float("nan")] * 2, [3.0, 4.0], [5.0, 6.0], [9.0, 10.0]],
        requires_grad=True,
    )
    discount = boundary_discount(
        gamma_step=0.9, gamma_terminated=0.0, gamma_truncated=0.0
    )
    kwargs: dict[str, Any] = dict(
        objective_data=data, sequence_ids=groups, step_ids=fixture_head_steps(data),  predictions=predictions
    )
    if algorithm == "dqn":
        obj = DqnObjective(
            reward=None,
            value=None,
            discount=discount,
            temperature=0.0,
            gate=None,
        )
        target = predictions.detach().clone()
        target[2] = torch.tensor([4.0, 5.0])
        kwargs.update(backup_action_predictions=target, backup_value_predictions=target)
    elif algorithm == "grpo":
        obj = GrpoObjective()
    else:
        obj = PpoObjective(
            discount=discount, reward=None, value=None
        )
        kwargs["value_predictions"] = torch.arange(
            5, dtype=torch.float32, requires_grad=True
        )
    losses, metrics = obj(**kwargs)
    loss = torch.stack(list(losses.values())).sum()
    assert torch.isfinite(loss)
    loss.backward()
    assert predictions.grad is not None
    assert torch.isfinite(predictions.grad).all()
    assert predictions.grad[1].count_nonzero() == 0
    if algorithm == "dqn":
        assert isinstance(metrics["backup"], torch.Tensor)
        torch.testing.assert_close(
            metrics["backup"][[0, 2, 3]], torch.tensor([12.35, 8.4, 4.0])
        )
