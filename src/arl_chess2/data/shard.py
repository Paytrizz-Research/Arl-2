"""Atomic 80-byte binary shard writer and reader for Arl-2."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from ..encoding.board import SAMPLE_V2_DTYPE


def write_manifest_atomic(path: str | Path, payload: dict[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, target)


def load_shard_v2(path: str | Path, mmap: bool = False) -> np.ndarray:
    """Load an 80-byte binary shard strictly validating record alignment."""
    p = Path(path)
    size = p.stat().st_size
    if size % SAMPLE_V2_DTYPE.itemsize != 0:
        raise ValueError(f"Corrupt shard {p}: size {size} not divisible by {SAMPLE_V2_DTYPE.itemsize}")
    if mmap:
        return np.memmap(p, dtype=SAMPLE_V2_DTYPE, mode="r")
    return np.fromfile(p, dtype=SAMPLE_V2_DTYPE)


class ShardWriterV2:
    """Buffered, atomic shard writer producing fixed-size 80-byte .bin shards."""

    def __init__(self, out_dir: str | Path, prefix: str = "shard", shard_size: int = 500_000) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.prefix = prefix
        self.shard_size = int(shard_size)
        self._buf: list[np.ndarray] = []
        self._count = 0
        self.shard_idx = 0
        self.total_written = 0
        self.shards: list[str] = []

    def add(self, rec: np.ndarray) -> None:
        n = int(rec.shape[0])
        if n == 0:
            return
        self._buf.append(rec)
        self._count += n
        if self._count >= self.shard_size:
            self.flush()

    def flush(self) -> Path | None:
        if self._count == 0:
            return None
        arr = np.concatenate(self._buf, axis=0)
        name = f"{self.prefix}_{self.shard_idx:05d}.bin"
        dest = self.out_dir / name
        tmp = dest.with_suffix(".bin.tmp")
        with tmp.open("wb") as f:
            f.write(arr.tobytes())
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, dest)
        self.shards.append(name)
        self.shard_idx += 1
        self.total_written += int(arr.shape[0])
        self._buf.clear()
        self._count = 0
        return dest

    def close(self) -> list[str]:
        self.flush()
        return list(self.shards)
