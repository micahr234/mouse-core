from __future__ import annotations

import copy
import threading
from random import Random
from typing import Any

import numpy as np
import pytest

from mouse_core.data import Augmenter, SequenceAugmentFieldSpec, compose
from mouse_core.data.augmenter import _stable_hash


def _rng_for_key(
    *,
    seed: int | None,
    seed_field: str,
    key: object,
    generation: int = 0,
) -> Random:
    base = 0 if seed is None else int(seed)
    return Random(f"augment:{base}:{generation}:{_stable_hash(seed_field, key)}")


def _permutation(rng: Random, size: int) -> np.ndarray:
    return np.asarray(rng.sample(range(size), k=size))


def test_disabled_augmenter_returns_input_step() -> None:
    step = {"action": 1, "reward": 2.0, "episode_index": 0}
    augment = Augmenter(
        enabled=False,
        seed_field="episode_index",
        fields=[
            {"type": 'linear', "input_field": 'reward', "output_field": 'reward', "scale_in_low": 0.0, "scale_out_low": 0.0, "scale_in_high": 1.0, "scale_out_high": 2.0}
        ],
    )
    assert augment(step) is step


def test_linear_scale_endpoints_copy_without_mutating_input() -> None:
    step = {"reward": 2.0, "obs_continuous": [1.0, 2.0], "episode_index": 0}
    original = copy.deepcopy(step)
    augment = Augmenter(
        seed_field="episode_index",
        fields=[
            {"type": 'linear', "input_field": 'reward', "output_field": 'reward', "scale_in_low": 0.0, "scale_out_low": 1.0, "scale_in_high": 1.0, "scale_out_high": 3.0},
            {"type": 'linear', "input_field": 'obs_continuous', "output_field": 'obs_continuous', "scale_in_low": 0.0, "scale_out_low": -1.0, "scale_in_high": 1.0, "scale_out_high": 2.0},
        ]
    )
    out = augment(step)
    assert step == original
    assert out is not step
    assert out["reward"] == 5.0
    assert out["obs_continuous"] == [2.0, 5.0]


def test_mask_probabilities_apply_to_configured_fields() -> None:
    step = {
        "action": 3,
        "reward": 1.5,
        "episode_done": 2,
        "observation": 7,
        "pixels": [10, 20],
        "step_index": 12,
        "episode_index": 0,
    }
    augment = Augmenter(
        seed=0,
        seed_field="episode_index",
        fields=[
            {"type": 'discrete', "input_field": 'action', "output_field": 'action', "mask_prob": 1.0},
            {"type": 'linear', "input_field": 'reward', "output_field": 'reward', "mask_prob": 1.0},
            {"type": 'discrete', "input_field": 'episode_done', "output_field": 'episode_done', "mask_prob": 1.0},
            {"type": 'discrete', "input_field": 'observation', "output_field": 'observation', "mask_prob": 1.0},
            {"type": 'image', "input_field": 'pixels', "output_field": 'pixels', "mask_prob": 1.0},
            {"type": 'discrete', "input_field": 'step_index', "output_field": 'step_index', "mask_prob": 1.0},
        ],
    )
    out = augment(step)
    assert out == {
        "action": 0,
        "reward": 0.0,
        "episode_done": 0,
        "observation": 0,
        "pixels": [0, 0],
        "step_index": 0,
        "episode_index": 0,
    }


def test_shared_action_permutation_also_permutates_action_value_targets() -> None:
    step = {"action": 0, "prev_action": 1, "q_star": [10.0, 20.0, 30.0], "episode_index": 0}
    expected_perm = _permutation(_rng_for_key(seed=0, seed_field="episode_index", key=0), 3)
    expected_inverse = np.empty_like(expected_perm)
    expected_inverse[expected_perm] = np.arange(len(expected_perm))
    augment = Augmenter(
        seed=0,
        seed_field="episode_index",
        fields=[
            {
                "type": "discrete_permute",
                "input_field": ("action", "prev_action"),
                "output_field": ("action", "prev_action"),
                "input_vector_field": "q_star",
                "output_vector_field": "q_star",
                "vocab_size": 3,
            }
        ],
    )
    out = augment(step)
    assert out["action"] == int(expected_perm[0])
    assert out["prev_action"] == int(expected_perm[1])
    assert out["q_star"] == np.take([10.0, 20.0, 30.0], expected_inverse).tolist()


def test_input_vector_field_is_skipped_when_absent() -> None:
    expected_perm = _permutation(_rng_for_key(seed=0, seed_field="episode_index", key=0), 3)
    augment = Augmenter(
        seed=0,
        seed_field="episode_index",
        fields=[
            {
                "type": "discrete_permute",
                "input_field": "action",
                "output_field": "action",
                "input_vector_field": "q_star",
                "output_vector_field": "q_star",
                "vocab_size": 3,
            }
        ],
    )
    out = augment({"action": 0, "episode_index": 0})
    assert out["action"] == int(expected_perm[0])
    assert "q_star" not in out


def test_mask_does_not_zero_vector_field() -> None:
    expected_perm = _permutation(_rng_for_key(seed=0, seed_field="episode_index", key=0), 3)
    expected_inverse = np.empty_like(expected_perm)
    expected_inverse[expected_perm] = np.arange(len(expected_perm))
    augment = Augmenter(
        seed=0,
        seed_field="episode_index",
        fields=[
            {
                "type": "discrete_permute",
                "input_field": "action",
                "output_field": "action",
                "input_vector_field": "q_star",
                "output_vector_field": "q_star",
                "vocab_size": 3,
                "mask_prob": 1.0,
            }
        ],
    )
    out = augment({"action": 0, "q_star": [10.0, 20.0, 30.0], "episode_index": 0})
    assert out["action"] == 0
    assert out["q_star"] == np.take([10.0, 20.0, 30.0], expected_inverse).tolist()


def test_vector_rename_writes_output_keeps_input() -> None:
    expected_perm = _permutation(_rng_for_key(seed=0, seed_field="episode_index", key=0), 3)
    expected_inverse = np.empty_like(expected_perm)
    expected_inverse[expected_perm] = np.arange(len(expected_perm))
    q = [10.0, 20.0, 30.0]
    augment = Augmenter(
        seed=0,
        seed_field="episode_index",
        fields=[
            {
                "type": "discrete_permute",
                "input_field": "action",
                "output_field": "action",
                "input_vector_field": "q_star",
                "output_vector_field": "q_star_aug",
                "vocab_size": 3,
            }
        ],
    )
    out = augment({"action": 0, "q_star": q, "episode_index": 0})
    assert out["q_star"] == q
    assert out["q_star_aug"] == np.take(q, expected_inverse).tolist()
    assert out["action"] == int(expected_perm[0])


def test_vector_on_input_field_raises() -> None:
    augment = Augmenter(
        seed=0,
        seed_field="episode_index",
        fields=[
            {
                "type": "discrete_permute",
                "input_field": "q_star",
                "output_field": "q_star",
                "vocab_size": 3,
            }
        ],
    )
    with pytest.raises(ValueError, match="input_vector_field"):
        augment({"q_star": [10.0, 20.0, 30.0], "episode_index": 0})


def test_mask_decisions_vary_per_step_within_one_generation() -> None:
    augment = Augmenter(
        seed=0,
        seed_field="episode_index",
        fields=[{"type": 'discrete', "input_field": 'action', "output_field": 'action', "mask_prob": 0.5}],
    )
    # Same seed key, same generation: masking must still be a per-step draw.
    outs = [augment({"action": 3, "episode_index": 0})["action"] for _ in range(64)]
    assert 0 in outs and 3 in outs


def test_reseed_replays_masks_and_permutations_for_the_same_generation() -> None:
    augment = Augmenter(
        seed=0,
        seed_field="episode_index",
        fields=[
            {"type": "discrete_permute", "input_field": "action", "vocab_size": 10,
              "mask_prob": 0.5, "mask_value": -1}
        ],
    )
    def sequence():
        return [augment({"action": i % 10, "episode_index": i // 8})["action"]
                for i in range(64)]

    augment.reseed(generation=7)
    first = sequence()
    augment.reseed(generation=7)
    assert sequence() == first
    augment.reseed(generation=8)
    assert sequence() != first


def test_reseed_generation_pins_thread_without_advancing_counter() -> None:
    augment = Augmenter(
        seed=0,
        seed_field="episode_index",
        fields=[
            {"type": "discrete_permute", "input_field": "action", "output_field": "action", "vocab_size": 10}
        ],
    )
    augment.reseed(generation=7)
    assert augment._generation == 0
    out = augment({"action": 0, "episode_index": 3})
    assert out["action"] == int(
        _permutation(_rng_for_key(seed=0, seed_field="episode_index", key=3, generation=7), 10)[0]
    )
    # Another thread on a different generation neither sees nor disturbs this pin.
    seen: dict[str, int] = {}

    def _other() -> None:
        augment.reseed(generation=8)
        seen["gen"] = augment._generation_for_call()
        seen["action"] = augment({"action": 0, "episode_index": 3})["action"]

    t = threading.Thread(target=_other)
    t.start()
    t.join()
    assert seen["gen"] == 8
    assert seen["action"] == int(
        _permutation(_rng_for_key(seed=0, seed_field="episode_index", key=3, generation=8), 10)[0]
    )
    assert augment._generation_for_call() == 7
    assert augment({"action": 0, "episode_index": 3})["action"] == out["action"]


def test_multi_field_mask_uses_one_decision_per_step() -> None:
    step = {"action": 3, "episode_done": 2, "episode_index": 0}
    augment = Augmenter(
        seed=0,
        seed_field="episode_index",
        fields=[{"type": 'discrete', "input_field": ('action', 'episode_done'), "output_field": ('action', 'episode_done'), "mask_prob": 0.5}],
    )
    out = augment(step)
    # One mask decision for the multi-field modality; either both kept or both zeroed.
    assert (out["action"], out["episode_done"]) in {(3, 2), (0, 0)}


def test_seed_field_shares_draws_across_steps() -> None:
    augment = Augmenter(
        seed=0,
        seed_field="episode_index",
        fields=[
            {"type": "discrete_permute", "input_field": 'action', "output_field": 'action', "vocab_size": 10}
        ],
    )
    a = augment({"action": 0, "episode_index": 7})
    b = augment({"action": 0, "episode_index": 7})
    c = augment({"action": 0, "episode_index": 8})
    assert a["action"] == b["action"]
    assert a["action"] == augment({"action": 0, "episode_index": 7})["action"]
    # Different seed keys use independent cached draws (may collide by chance).
    assert isinstance(c["action"], int)


def test_reseed_changes_draws_for_same_key() -> None:
    augment = Augmenter(
        seed=0,
        seed_field="episode_index",
        fields=[
            {"type": "discrete_permute", "input_field": "action", "output_field": "action", "vocab_size": 10}
        ],
    )
    before = augment({"action": 0, "episode_index": 7})
    assert before["action"] == int(
        _permutation(_rng_for_key(seed=0, seed_field="episode_index", key=7, generation=0), 10)[0]
    )
    augment.reseed()
    after = augment({"action": 0, "episode_index": 7})
    assert after["action"] == int(
        _permutation(_rng_for_key(seed=0, seed_field="episode_index", key=7, generation=1), 10)[0]
    )
    assert after["action"] == augment({"action": 0, "episode_index": 7})["action"]


def test_compose_reseed_forwards_to_augmenter() -> None:
    augment = Augmenter(
        seed=0,
        seed_field="episode_index",
        fields=[
            {"type": "discrete_permute", "input_field": "action", "output_field": "action", "vocab_size": 10}
        ],
    )
    transform = compose(stages=(augment,))
    assert augment._generation == 0
    transform.reseed()
    assert augment._generation == 1
    out = transform({"action": 0, "episode_index": 7, "extra": 1})
    assert out["extra"] == 1
    assert out["action"] == int(
        _permutation(_rng_for_key(seed=0, seed_field="episode_index", key=7, generation=1), 10)[0]
    )


def test_missing_seed_field_raises() -> None:
    augment = Augmenter(
        seed_field="episode_index",
        fields=[
            {"type": "discrete_permute", "input_field": 'action', "output_field": 'action', "vocab_size": 10}
        ],
    )
    with pytest.raises(KeyError, match="episode_index"):
        augment({"action": 0})


def test_missing_input_field_is_skipped() -> None:
    augment = Augmenter(
        seed_field="episode_index",
        fields=[
            {"type": "discrete_permute", "input_field": 'action', "output_field": 'action', "vocab_size": 10}
        ],
    )
    assert augment({"episode_index": 0}) == {"episode_index": 0}


@pytest.mark.parametrize('kind', ['discrete', 'discrete_permute', 'linear', 'image'])
@pytest.mark.parametrize('payload', [{}, {'value': None, 'q': None}])
def test_absent_or_none_inputs_do_not_create_augmented_outputs(kind, payload):
    field: dict[str, Any] = dict(type=kind, input_field='value', output_field='augmented')
    if kind == 'discrete_permute':
        field.update(vocab_size=4, input_vector_field='q', output_vector_field='augmented_q')
    augment = Augmenter(seed_field='episode_index', fields=[field])
    row = {'episode_index': 0, **payload}
    assert augment(row) == row


def test_discrete_and_done_permutations_use_configured_vocab_sizes() -> None:
    step = {"episode_done": 2, "observation": 1, "episode_index": 0}
    rng = _rng_for_key(seed=0, seed_field="episode_index", key=0)
    done_perm = _permutation(rng, 3)
    obs_perm = _permutation(rng, 4)
    augment = Augmenter(
        seed=0,
        seed_field="episode_index",
        fields=[
            {"type": "discrete_permute", "input_field": 'episode_done', "output_field": 'episode_done', "vocab_size": 3},
            {"type": "discrete_permute", "input_field": 'observation', "output_field": 'observation', "vocab_size": 4},
        ],
    )
    out = augment(step)
    assert out["episode_done"] == int(done_perm[2])
    assert out["observation"] == int(obs_perm[1])


def test_image_scale_shift_clamps_to_pixel_range() -> None:
    step = {"obs_image": [-10, 10, 300], "episode_index": 0}
    augment = Augmenter(
        seed_field="episode_index",
        fields=[
            {"type": 'image', "input_field": 'obs_image', "output_field": 'obs_image', "scale_mean": 2.0, "shift_mean": 10.0}
        ]
    )
    assert augment(step)["obs_image"] == [0, 30, 255]


@pytest.mark.parametrize("scale", [1.0, 2.0])
def test_augmenter_rename_writes_output_keeps_input(scale) -> None:
    step = {"reward": 1.0, "episode_index": 0}
    augment = Augmenter(
        seed_field="episode_index",
        fields=[
            {
                "type": "linear",
                "input_field": "reward",
                "output_field": "reward_aug",
                "scale_in_low": 0.0,
                "scale_out_low": 0.0,
                "scale_in_high": 1.0,
                "scale_out_high": scale,
            }
        ]
    )
    out = augment(step)
    assert out["reward"] == 1.0
    assert out["reward_aug"] == scale


@pytest.mark.parametrize("action", [1.5, -0.5, "1", True])
def test_permutation_rejects_noninteger_action_ids(action):
    augment = Augmenter(seed=0, seed_field="episode_index", fields=[
        {"type": "discrete_permute", "input_field": "action", "vocab_size": 3}
    ])
    with pytest.raises(ValueError, match="integer id"):
        augment({"action": action, "episode_index": 0})


def test_invalid_mask_probability_raises() -> None:
    with pytest.raises(ValueError, match="reward"):
        SequenceAugmentFieldSpec(input_field="reward",
            output_field="reward", type="linear", mask_prob=1.1)


def test_linear_scale_endpoints_must_be_complete() -> None:
    with pytest.raises(ValueError, match="scale_in_low"):
        SequenceAugmentFieldSpec(
            input_field="reward",
            output_field="reward", type="linear", scale_in_low=0.0, scale_out_low=0.0
        )


@pytest.mark.parametrize("kind", ["discrete", "discrete_permute"])
def test_discrete_scale_shift_raises(kind) -> None:
    with pytest.raises(ValueError, match="only apply to type='image'"):
        SequenceAugmentFieldSpec(
            input_field="observation",
            output_field="observation",
            type=kind,
            vocab_size=10,
            scale_mean=2.0,
            shift_mean=5.0,
        )


def test_linear_scale_input_endpoints_must_differ() -> None:
    with pytest.raises(ValueError, match="must differ"):
        SequenceAugmentFieldSpec(
            input_field="reward",
            output_field="reward",
            type="linear",
            scale_in_low=1.0,
            scale_out_low=0.0,
            scale_in_high=1.0,
            scale_out_high=2.0,
        )


def test_input_vector_field_requires_discrete_permute() -> None:
    with pytest.raises(ValueError, match="input_vector_field requires type='discrete_permute'"):
        SequenceAugmentFieldSpec(
            input_field="action",
            output_field="action",
            type="discrete",
            vocab_size=3,
            input_vector_field="q_star",
            output_vector_field="q_star",
        )


def test_input_vector_field_must_not_overlap_input_field() -> None:
    with pytest.raises(ValueError, match="also appear on input_field"):
        SequenceAugmentFieldSpec(
            input_field=("action", "q_star"),
            output_field=("action", "q_star"),
            type="discrete_permute",
            vocab_size=3,
            input_vector_field="q_star",
            output_vector_field="q_star",
        )


def test_output_vector_field_defaults_to_input() -> None:
    spec = SequenceAugmentFieldSpec(
        input_field="action",
        type="discrete_permute",
        vocab_size=3,
        input_vector_field="q_star",
    )
    assert spec.output_field == "action"
    assert spec.output_vector_field == "q_star"


def test_output_vector_field_requires_input() -> None:
    with pytest.raises(ValueError, match="output_vector_field requires"):
        SequenceAugmentFieldSpec(
            input_field="action",
            type="discrete_permute",
            vocab_size=3,
            output_vector_field="q_star",
        )


def test_vector_field_arity_mismatch() -> None:
    with pytest.raises(ValueError, match="arity mismatch"):
        SequenceAugmentFieldSpec(
            input_field="action",
            output_field="action",
            type="discrete_permute",
            vocab_size=3,
            input_vector_field=("q_star", "q_star_2"),
            output_vector_field="q_star",
        )


def test_optional_action_stays_absent_while_value_labels_are_permuted():
    augment = Augmenter(seed=12, seed_field='episode_index', fields=[{
        'type': "discrete_permute", 'input_field': 'action',
        'input_vector_field': 'q', 'vocab_size': 4,
    }])
    row = {'episode_index': 0, 'q': [1., 3., 5., 7.]}
    reset = augment(row)
    assert 'action' not in reset and 'action' not in row
    for action, value in enumerate(row['q']):
        active = augment({**row, 'action': action})
        assert reset['q'][active['action']] == value


@pytest.mark.parametrize("vocab_size", [None, 0, -1])
def test_discrete_permute_requires_positive_vocab_size(vocab_size):
    with pytest.raises(ValueError, match="vocab_size must be positive"):
        SequenceAugmentFieldSpec(type="discrete_permute", input_field="action", vocab_size=vocab_size)


@pytest.mark.parametrize("permute", [True, False])
def test_removed_permute_flag_is_rejected(permute):
    with pytest.raises(TypeError, match="permute"):
        Augmenter(seed_field="episode_index", fields=[{
            "type": "discrete", "input_field": "action", "vocab_size": 4,
            "permute": permute,
        }])
