"""FIFO replay of complete episodes with reproducible, with-replacement draws."""

from bisect import bisect_left
from collections.abc import Iterable, Sequence
from random import Random
from typing import Any, Literal, Protocol


class ReplayEntry(Protocol):
    @property
    def decisions(self) -> Sequence[Any]: ...


class ReplayBuffer[Episode: ReplayEntry]:
    """Index episode references, leaving storage and tokenization to the caller.

    Capacity counts nonempty episodes. Draws return episodes or (episode, decision)
    pairs. Use append for initial history and extend_rollout for online groups. A
    queued draw keeps its episode alive independently of subsequent FIFO eviction.
    Pass batch_rng(seed, batch_index) for reproducible draws with random.Random.
    The training step controls the recent window independently of the batch index.
    """

    def __init__(self, *, capacity: int | Literal["inf"], sample_unit="episode",
                 recent_probability=0.0, recent_step_count=0):
        if capacity != "inf" and (type(capacity) is not int or capacity < 1):
            raise ValueError("Replay capacity must be a positive integer or 'inf'")
        if sample_unit not in ("episode", "decision"):
            raise ValueError("Replay sample unit must be episode or decision")
        if (type(recent_probability) not in (int, float) or not 0 <= recent_probability <= 1
                or type(recent_step_count) is not int or recent_step_count < 0
                or (recent_probability and not recent_step_count)):
            raise ValueError("Invalid recent replay probability or step count")
        self.capacity = capacity
        self.sample_unit = sample_unit
        self.recent_probability = recent_probability
        self.recent_step_count = recent_step_count
        self.episodes: list[Episode] = []
        self.items: list[Episode | tuple[Episode, Any]] = []
        self.transition_count = 0
        # Cumulative online item counts, including items evicted since collection.
        self.rollout_ends: list[tuple[int, int]] = []

    def append(self, episode: Episode) -> None:
        if not episode.decisions:
            return
        self.episodes.append(episode)
        self.transition_count += len(episode.decisions)
        if self.sample_unit == "episode":
            self.items.append(episode)
        else:
            self.items.extend((episode, decision) for decision in episode.decisions)
        if isinstance(self.capacity, int) and len(self.episodes) > self.capacity:
            oldest = self.episodes.pop(0)
            self.transition_count -= len(oldest.decisions)
            count = 1 if self.sample_unit == "episode" else len(oldest.decisions)
            del self.items[:count]

    def extend_rollout(self, episodes: Iterable[Episode], *, training_step: int) -> list[Episode]:
        """Append one online group in collection order, including empty groups."""
        if self.rollout_ends and training_step < self.rollout_ends[-1][0]:
            raise ValueError('Online rollout steps must be nondecreasing')
        added = []
        size = 0
        for episode in episodes:
            self.append(episode)
            added.append(episode)
            size += bool(episode.decisions) if self.sample_unit == "episode" else len(episode.decisions)
        if self.recent_step_count:
            previous = self.rollout_ends[-1][1] if self.rollout_ends else 0
            self.rollout_ends.append((training_step, previous + size))
        return added

    def _recent_start(self, training_step):
        if not self.recent_probability or not self.rollout_ends:
            return 0
        first_step = training_step - self.recent_step_count + 1
        first = bisect_left(self.rollout_ends, (first_step, 0))
        previous = self.rollout_ends[first - 1][1] if first else 0
        size = self.rollout_ends[-1][1] - previous
        # Empty windows fall back to uniform. Eviction can trim the recent suffix.
        return max(0, len(self.items) - size) if size else 0

    def sample(self, count, rng: Random, *, training_step=0):
        return self._draw(count, rng, self._recent_start(training_step))

    def _draw(self, count, rng, recent_start):
        if type(count) is not int or count < 1 or not self.items:
            raise ValueError("Sampling requires a positive budget and nonempty replay")
        if not recent_start:
            return rng.choices(self.items, k=count)
        # Interleave pool and item draws so N draws equal N one-item draws.
        batch = []
        for _ in range(count):
            start = recent_start if rng.random() < self.recent_probability else 0
            batch.append(self.items[rng.randrange(start, len(self.items))])
        return batch

    def sample_tokens(self, budget, rng: Random, *, token_count, training_step=0):
        """Stop at exact fit or discard the first draw that would overflow."""
        if type(budget) is not int or budget < 1:
            raise ValueError("Token budget must be a positive integer")
        recent_start = self._recent_start(training_step)
        batch, used = [], 0
        while used < budget:
            item = self._draw(1, rng, recent_start)[0]
            count = token_count(item)
            if type(count) is not int or count < 1:
                raise ValueError("Each replay sample must have a positive integer token count")
            if used + count > budget:
                if not batch:
                    raise ValueError("A complete replay sample exceeds batch_token_budget")
                break
            batch.append(item)
            used += count
        return batch
