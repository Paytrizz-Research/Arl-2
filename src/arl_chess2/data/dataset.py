"""Multi-directory 80-byte binary shard dataset with dynamic Stage B annealing filters."""

from __future__ import annotations

import queue
import random
import threading
from pathlib import Path
from typing import Iterator

import numpy as np

from .shard import load_shard_v2


def filter_records_for_stage(
    arr: np.ndarray,
    *,
    min_eval_depth: int = 0,
    min_puzzle_elo: int = 0,
    allowed_sources: tuple[int, ...] | None = None,
) -> np.ndarray:
    """Apply Stage A/B quality filters directly on an 80-byte numpy structured array."""
    if arr.shape[0] == 0:
        return arr
    if min_eval_depth <= 0 and min_puzzle_elo <= 0 and allowed_sources is None:
        return arr

    flags = arr["meta"][:, 3]
    src = (flags >> 3) & 0x03
    keep = np.ones(arr.shape[0], dtype=np.bool_)

    if allowed_sources is not None:
        src_ok = np.zeros(arr.shape[0], dtype=np.bool_)
        for s in allowed_sources:
            src_ok |= src == int(s)
        keep &= src_ok

    if min_eval_depth > 0:
        # Apply eval_depth gate to SOURCE_EVAL (1) records
        is_eval = src == 1
        keep &= (~is_eval) | (arr["eval_depth"] >= int(min_eval_depth))

    if min_puzzle_elo > 0:
        # Apply puzzle_elo gate to SOURCE_PUZZLE (2) records
        is_puz = src == 2
        keep &= (~is_puz) | (arr["puzzle_elo"] >= int(min_puzzle_elo))

    return arr[keep]


class Arl2ShardDataset:
    """Streams shuffled mini-batches of 80-byte records across multiple directories."""

    def __init__(
        self,
        data_dirs: list[str | Path],
        *,
        split: str = "train",
        min_eval_depth: int = 0,
        min_puzzle_elo: int = 0,
        allowed_sources: tuple[int, ...] | None = None,
        seed: int = 42,
    ) -> None:
        self.data_dirs = [Path(d) for d in data_dirs]
        self.split = split
        self.min_eval_depth = int(min_eval_depth)
        self.min_puzzle_elo = int(min_puzzle_elo)
        self.allowed_sources = allowed_sources
        self.seed = int(seed)

        pattern = f"{split}_*.bin"
        self.shard_paths: list[Path] = []
        for d in self.data_dirs:
            if d.exists():
                self.shard_paths.extend(sorted(d.glob(pattern)))
        if not self.shard_paths:
            raise FileNotFoundError(
                f"No '{pattern}' shards found in directories: {[str(d) for d in self.data_dirs]}"
            )

    def __len__(self) -> int:
        return len(self.shard_paths)

    def estimate_total_samples(self) -> int:
        if self.min_eval_depth <= 0 and self.min_puzzle_elo <= 0 and self.allowed_sources is None:
            total = 0
            for p in self.shard_paths:
                total += p.stat().st_size // 80
            return total

        total = 0
        for p in self.shard_paths:
            arr = load_shard_v2(p, mmap=True)
            filtered = filter_records_for_stage(
                arr,
                min_eval_depth=self.min_eval_depth,
                min_puzzle_elo=self.min_puzzle_elo,
                allowed_sources=self.allowed_sources,
            )
            total += int(filtered.shape[0])
        return total

    def iter_batches(
        self,
        batch_size: int,
        *,
        epoch: int = 0,
        start_shard_idx: int = 0,
        shuffle: bool = True,
        drop_last: bool = False,
        prefetch: int = 2,
    ) -> Iterator[tuple[int, np.ndarray]]:
        """Yield (shard_order_idx, raw_80byte_batch) with background shard prefetch."""
        rng = random.Random(self.seed + epoch * 9973)
        order = list(self.shard_paths)
        if shuffle:
            rng.shuffle(order)

        if start_shard_idx >= len(order):
            return

        q: queue.Queue[tuple[int, np.ndarray] | None] = queue.Queue(maxsize=max(1, prefetch))
        stop_flag = threading.Event()

        def _producer() -> None:
            for s_idx in range(start_shard_idx, len(order)):
                if stop_flag.is_set():
                    break
                arr = load_shard_v2(order[s_idx], mmap=False)
                arr = filter_records_for_stage(
                    arr,
                    min_eval_depth=self.min_eval_depth,
                    min_puzzle_elo=self.min_puzzle_elo,
                    allowed_sources=self.allowed_sources,
                )
                if arr.shape[0] == 0:
                    continue
                if shuffle:
                    perm = np.random.default_rng(self.seed + epoch * 100_003 + s_idx).permutation(arr.shape[0])
                    arr = arr[perm]
                q.put((s_idx, arr))
            q.put(None)

        worker = threading.Thread(target=_producer, daemon=True, name=f"arl2-prefetch-{self.split}")
        worker.start()

        try:
            carry: np.ndarray | None = None
            while True:
                item = q.get()
                if item is None:
                    break
                s_idx, arr = item
                if carry is not None and carry.shape[0] > 0:
                    arr = np.concatenate([carry, arr], axis=0)
                    carry = None
                n = int(arr.shape[0])
                full = (n // batch_size) * batch_size
                for offset in range(0, full, batch_size):
                    yield s_idx, arr[offset : offset + batch_size]
                if full < n:
                    carry = arr[full:].copy()

            if carry is not None and carry.shape[0] > 0 and not drop_last:
                yield len(order) - 1, carry
        finally:
            stop_flag.set()
            worker.join(timeout=2.0)
