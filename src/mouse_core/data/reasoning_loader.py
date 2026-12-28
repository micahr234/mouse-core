"""Whole-episode sampling from a live reasoning dataset; no generation here."""
from __future__ import annotations

from typing import Literal, TYPE_CHECKING

from tensordict import TensorDict

from mouse_core.data.dataloader import batch_rng
from mouse_core.data.reasoning_dataset import ReasoningDataset, pack_reasoning_episodes


if TYPE_CHECKING:
    from mouse_core.models.sequential_reasoner import ReasoningBatch


class ReasoningDataLoader:
    """Sequential cycling or uniform random sampling with replacement.

    Exactly one batch budget must be enabled. Token-budget batches can exceed
    the budget by their final whole episode. A small dataset can serve larger
    batches by repeating episodes. Each random batch has its own seeded stream.
    Writes are observed on the next call; no refresh, workers, or prefetch is used.
    """

    def __init__(self, *, dataset: ReasoningDataset, sample_budget: int | None,
                 token_budget: int | None, sampling: Literal['sequential', 'random'],
                 seed: int) -> None:
        if not isinstance(dataset, ReasoningDataset):
            raise TypeError('dataset must be a ReasoningDataset')
        if (sample_budget is None) == (token_budget is None):
            raise ValueError('Set exactly one of sample_budget or token_budget')
        for name, value in [('sample_budget', sample_budget), ('token_budget', token_budget)]:
            if value is not None and (type(value) is not int or value < 1):
                raise ValueError(f'{name} must be a positive integer or None')
        if sampling not in ('sequential', 'random'):
            raise ValueError('sampling must be sequential or random')
        self.dataset = dataset
        self.sample_budget, self.token_budget = sample_budget, token_budget
        self.sampling = sampling
        if type(seed) is not int or seed < 0:
            raise ValueError('seed must be a nonnegative integer')
        self.seed = seed
        self._next_k = 0
        self._cursor = dataset.first_id
        self.sampled_steps: list[int] = []

    def next_batch(self) -> tuple[ReasoningBatch, TensorDict]:
        if not len(self.dataset):
            raise ValueError('Reasoning dataset is empty; add generated episodes before sampling')
        rng = batch_rng(self.seed, self._next_k, namespace="reasoning") if self.sampling == 'random' else None
        chosen, tokens = [], 0
        while ((self.sample_budget is None or len(chosen) < self.sample_budget)
               and (self.token_budget is None or tokens < self.token_budget)):
            if rng is None:
                self._cursor = max(self._cursor, self.dataset.first_id)
                if self._cursor >= self.dataset.next_id:
                    self._cursor = self.dataset.first_id
                episode = self.dataset[self._cursor - self.dataset.first_id]
                self._cursor += 1
            else:
                episode = self.dataset[rng.randrange(len(self.dataset))]
            chosen.append(episode)
            tokens += episode.token_count
        batch = pack_reasoning_episodes(chosen)
        self.sampled_steps = [episode.generated_step for episode in chosen]
        self._next_k += 1
        return batch

    def close(self) -> None:
        """Reset this loader without deleting the caller-owned dataset."""
        self.sampled_steps.clear()
        self._next_k = 0
        self._cursor = self.dataset.first_id
