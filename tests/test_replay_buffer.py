"""Deterministic online replay, independent of any particular environment."""

import random
from dataclasses import dataclass

import pytest

from mouse_core.data import ReplayBuffer, batch_rng


@dataclass
class Episode:
    decisions: tuple[int, ...]


@pytest.mark.parametrize("unit", ["episode", "decision"])
def test_replay_retains_complete_episodes_and_queued_references(unit):
    replay = ReplayBuffer[Episode](capacity=2, sample_unit=unit)
    a, b, c = Episode((0, 1)), Episode((2,)), Episode((3, 4, 5))
    replay.append(a)
    queued = replay.sample(1, random.Random(7))
    replay.extend_rollout(iter([b, Episode(()), c]), training_step=1)
    assert replay.episodes == [b, c]
    assert replay.transition_count == 4
    if unit == "episode":
        assert replay.items == [b, c]
        assert queued[0] is a
    else:
        assert replay.items == [(b, 2), (c, 3), (c, 4), (c, 5)]
        assert queued[0] == (a, 0)


def test_replay_mixture_preserves_random_stream_and_empty_window_fallback():
    replay = ReplayBuffer[Episode](capacity="inf", recent_probability=0.5, recent_step_count=2)
    first, second, third = [Episode((i,)) for i in range(3)]
    replay.append(first)
    replay.extend_rollout([second], training_step=2)
    replay.extend_rollout([third], training_step=3)
    replay.extend_rollout([], training_step=4)
    rng = random.Random(17)
    expected = random.Random(17)
    draws = [replay.items[expected.randrange(2 if expected.random() < 0.5 else 0, 3)] for _ in range(20)]
    assert replay.sample(20, rng, training_step=4) == draws
    assert replay.sample(8, rng, training_step=5) == expected.choices(replay.items, k=8)
    assert rng.getstate() == expected.getstate()
    with pytest.raises(ValueError, match="nondecreasing"):
        replay.extend_rollout([first], training_step=3)
    assert replay.episodes == [first, second, third]


@pytest.mark.parametrize("budget, consumed", [(6, 2), (7, 3)])
def test_token_budget_draws_through_overflow_but_stops_on_exact_fit(budget, consumed):
    replay = ReplayBuffer[Episode](capacity=1)
    item = Episode((1,))
    replay.append(item)
    rng, expected = random.Random(42), random.Random(42)
    assert replay.sample_tokens(budget, rng, token_count=lambda _: 3) == [item, item]
    expected.choices([item], k=consumed)
    assert rng.getstate() == expected.getstate()
    with pytest.raises(ValueError, match="exceeds"):
        replay.sample_tokens(2, rng, token_count=lambda _: 3)
    with pytest.raises(ValueError, match="positive"):
        replay.sample_tokens(2, rng, token_count=lambda _: 0)


@pytest.mark.parametrize("probability", [0.0, 0.5, 1.0])
def test_replay_batch_is_independent_of_prior_draws(probability):
    replay = ReplayBuffer[Episode](capacity="inf", sample_unit="decision",
                                   recent_probability=probability, recent_step_count=2)
    replay.append(Episode((0, 1, 2)))
    replay.extend_rollout([Episode((3, 4))], training_step=7)
    expected = replay.sample(32, batch_rng(31, 5), training_step=8)
    replay.sample_tokens(20, batch_rng(31, 4), token_count=lambda item: item[1] + 1, training_step=8)
    assert replay.sample(32, batch_rng(31, 5), training_step=8) == expected
    rng = batch_rng(31, 5)
    assert [replay.sample(1, rng, training_step=8)[0] for _ in range(32)] == expected
    assert replay.sample_tokens(32, batch_rng(31, 5), token_count=lambda _: 1, training_step=8) == expected
    decisions = [item[1] for item in expected if isinstance(item, tuple)]
    assert len(decisions) == 32
    if probability == 1:
        assert min(decisions) >= 3
    else:
        assert min(decisions) < 3
