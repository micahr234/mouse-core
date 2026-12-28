"""CPU-only benchmark of the production shared-memory DataLoader.

Use --workers 0 4 to compare serial preparation with four persistent processes.
The historical standard.json/free_threaded.json results predate the single-budget
API; they used the prototype transport described by their recorded settings.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import statistics
import sys
import time

import torch
from datasets import Dataset

from bench_dataloader import _stores, _train_transform
from mouse_core.data import DataLoader, Datastore


class DiskStore(Datastore):
    def __init__(self, path):
        super().__init__(name=str(path))
        self.dataset = Dataset.load_from_disk(str(path))

    def to_dataset(self):
        return self.dataset


def batch_values(batch):
    """Expose tensor values and metadata for exact comparisons across worker counts."""
    return tuple(part.to_dict() for part in batch)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tokenizer", default="Qwen/Qwen3-0.6B", help="cached tokenizer name or local directory")
    parser.add_argument("--workers", type=int, nargs="+", default=[0, 4])
    parser.add_argument("--token-budgets", type=int, nargs="+", default=[10000, 52000])
    parser.add_argument("--iters", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        parser.error("Set CUDA_VISIBLE_DEVICES='' for this CPU-only benchmark")
    if min(args.iters, args.repeats, *args.token_budgets) < 1 or min(args.workers) < 0:
        parser.error("Budgets, iterations and repeats must be positive; workers nonnegative")
    torch.set_num_threads(1)
    args.data_dir.mkdir(parents=True, exist_ok=True)
    if not (args.data_dir / "store0").exists():
        for i, store in enumerate(_stores(n_stores=2, steps=2560)):
            store.to_dataset().save_to_disk(str(args.data_dir / f"store{i}"))
    stores: list[Datastore] = [DiskStore(args.data_dir / f"store{i}") for i in range(2)]
    transform = _train_transform(tokenizer_source=args.tokenizer, local_files_only=True)
    results = {"python": sys.version, "torch": torch.__version__, "results": []}
    for budget in args.token_budgets:
        def make_loader(num_workers):
            return DataLoader(stores=stores, transform=transform, token_budget=budget,
                              sample_field="episode_index", prefetch=4, seed=0, num_workers=num_workers)

        with make_loader(0) as reference:
            expected = [batch_values(reference.next_batch()) for _ in range(4)]
        for repeat in range(args.repeats):
            for workers in args.workers:
                started = time.perf_counter()
                with make_loader(workers) as loader:
                    batch = loader.next_batch()
                    first_ms = (time.perf_counter() - started) * 1000
                    for index, target in enumerate(expected):
                        if index:
                            batch = loader.next_batch()
                        for actual, expected_part in zip(batch_values(batch), target, strict=True):
                            assert actual.keys() == expected_part.keys()
                            for key, value in actual.items():
                                if isinstance(value, torch.Tensor):
                                    torch.testing.assert_close(value, expected_part[key], rtol=0, atol=0, equal_nan=True)
                                else:
                                    assert value == expected_part[key]
                    started, tokens = time.perf_counter(), 0
                    waits = []
                    for _ in range(args.iters):
                        before = time.perf_counter()
                        inputs, _ = loader.next_batch()
                        waits.append((time.perf_counter() - before) * 1000)
                        tokens += inputs["token_ids"].shape[0]
                    elapsed = time.perf_counter() - started
                result = dict(token_budget=budget, workers=workers, repeat=repeat,
                              first_ms=first_ms, ms_per_batch=1000 * elapsed / args.iters,
                              tokens_per_second=tokens / elapsed,
                              mean_tokens=tokens / args.iters, verified_batches=4,
                              median_wait_ms=statistics.median(waits))
                results["results"].append(result)
                args.output.write_text(json.dumps(results, indent=2) + "\n")
                print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
