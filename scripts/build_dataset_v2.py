"""Unified resumable streaming dataset builder for Arl-2 (exact 80-byte shards).

Zero raw extraction to disk! Streams directly from HTTP URLs or local .zst archives:
  - eval    : https://database.lichess.org/lichess_db_eval.jsonl.zst (Multi-PV 1..3 + reply_move)
  - puzzles : https://database.lichess.org/lichess_db_puzzle.csv.zst (Popularity>=70, NbPlays>=50)
  - games   : Lichess standard rated .pgn.zst (Elo>=2200, Normal, TC>=180s, anti-blunder<=100cp)

Examples:
  python scripts/build_dataset_v2.py --mode eval --out-dir data/v2_eval --max-positions 30000000
  python scripts/build_dataset_v2.py --mode puzzles --out-dir data/v2_puzzles --max-positions 6000000
  python scripts/build_dataset_v2.py --mode games --source https://database.lichess.org/standard/lichess_db_standard_rated_2026-11.pgn.zst --out-dir data/v2_games --max-positions 2500000
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import random
import signal
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import httpx
import numpy as np
import zstandard as zstd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from arl_chess2.data import (  # noqa: E402
    ShardWriterV2,
    iter_fishtest_game_chunks,
    iter_games_v2_zst,
    iter_parquet_row_groups,
    list_fishtest_pgn_files,
    parse_eval_db_record_v2,
    parse_fishtest_game_chunk,
    parse_grouped_parquet_fens,
    parse_puzzle_row_v2,
    write_manifest_atomic,
)
from arl_chess2.encoding import SAMPLE_V2_DTYPE, canonical_fen_hash  # noqa: E402

DEFAULT_SOURCES = {
    "eval": "https://database.lichess.org/lichess_db_eval.jsonl.zst",
    "puzzles": "https://database.lichess.org/lichess_db_puzzle.csv.zst",
    "eval-parquet": "Lichess/chess-position-evaluations",
    "fishtest": "official-stockfish/fishtest_pgns",
}


def _worker_parse_parquet(payload: tuple) -> list[tuple[int, bytes]]:
    groups, min_depth, multipv_tau, dead_pos_keep, endgame_pieces, only_move_gap_cp, flat_keep, seed = payload
    return parse_grouped_parquet_fens(
        groups,
        min_depth=min_depth,
        multipv_tau=multipv_tau,
        dead_pos_keep=dead_pos_keep,
        endgame_pieces=endgame_pieces,
        only_move_gap_cp=only_move_gap_cp,
        flat_keep=flat_keep,
        seed=seed,
    )


def _worker_parse_fishtest_chunk(payload: tuple) -> tuple[list[bytes], list[bytes]]:
    games, min_depth, dead_pos_keep, endgame_pieces, val_ratio, seed = payload
    return parse_fishtest_game_chunk(
        games,
        min_depth=min_depth,
        dead_pos_keep=dead_pos_keep,
        endgame_pieces=endgame_pieces,
        val_ratio=val_ratio,
        seed=seed,
    )


def _download_bytes(url: str) -> bytes:
    timeout = httpx.Timeout(connect=20.0, read=120.0, write=20.0, pool=20.0)
    with httpx.Client(follow_redirects=True, timeout=timeout) as client:
        resp = client.get(url)
        resp.raise_for_status()
        return resp.content


def _hf_sync_new_shards(
    out_dir: Path,
    repo_id: str | None,
    remote_dir: str | None,
    uploaded: set[str],
    *,
    force_manifest: bool = True,
) -> None:
    if not repo_id or not remote_dir:
        return
    try:
        from huggingface_hub import HfApi

        token = os.environ.get("HF_TOKEN") or None
        api = HfApi(token=token)
        clean_dir = remote_dir.strip("/")
        new_files = [
            p for p in sorted(out_dir.glob("*.bin"))
            if p.name not in uploaded and p.is_file()
        ]
        if new_files:
            for p in new_files:
                api.upload_file(
                    path_or_fileobj=str(p),
                    path_in_repo=f"{clean_dir}/{p.name}",
                    repo_id=repo_id,
                    repo_type="dataset",
                )
                uploaded.add(p.name)
            print(f"[HF-Sync] Uploaded {len(new_files)} new shard(s) -> {repo_id}/{clean_dir}", flush=True)
        if force_manifest:
            for meta_name in ("builder_state.json", "manifest.json"):
                mp = out_dir / meta_name
                if mp.exists():
                    api.upload_file(
                        path_or_fileobj=str(mp),
                        path_in_repo=f"{clean_dir}/{meta_name}",
                        repo_id=repo_id,
                        repo_type="dataset",
                    )
    except Exception as exc:
        print(f"[HF-Sync] Warning: sync failed ({exc}); will retry later.", flush=True)


class _HTTPStreamReader(io.RawIOBase):
    """Adapts an httpx streaming byte iterator into a readable stream for zstandard."""

    def __init__(self, chunk_iter: Iterator[bytes]) -> None:
        self._iter = chunk_iter
        self._buf = bytearray()
        self._eof = False

    def readable(self) -> bool:
        return True

    def readinto(self, b) -> int:
        mv = memoryview(b)
        want = len(mv)
        while len(self._buf) < want and not self._eof:
            try:
                chunk = next(self._iter)
                if chunk:
                    self._buf.extend(chunk)
            except StopIteration:
                self._eof = True
                break
        n = min(want, len(self._buf))
        if n == 0:
            return 0
        mv[:n] = self._buf[:n]
        del self._buf[:n]
        return n


@contextmanager
def open_zst_text_stream(source: str) -> Iterator[io.TextIOWrapper]:
    dctx = zstd.ZstdDecompressor()
    if source.startswith("http://") or source.startswith("https://"):
        timeout = httpx.Timeout(connect=20.0, read=120.0, write=20.0, pool=20.0)
        with httpx.Client(follow_redirects=True, timeout=timeout) as client:
            with client.stream("GET", source) as resp:
                resp.raise_for_status()
                raw_stream = _HTTPStreamReader(resp.iter_bytes(chunk_size=1 << 16))
                with dctx.stream_reader(raw_stream) as reader:
                    yield io.TextIOWrapper(reader, encoding="utf-8", errors="replace", newline="")
    else:
        with Path(source).open("rb") as fh:
            with dctx.stream_reader(fh) as reader:
                yield io.TextIOWrapper(reader, encoding="utf-8", errors="replace", newline="")


def _load_state(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {
        "rows_scanned": 0,
        "train_written": 0,
        "val_written": 0,
        "eval_puzzles_saved": 0,
        "train_shard_idx": 0,
        "val_shard_idx": 0,
        "completed": False,
    }


def _save_state_and_manifest(
    out_dir: Path,
    args: argparse.Namespace,
    state: dict,
    train_writer: ShardWriterV2,
    val_writer: ShardWriterV2,
    source: str,
) -> None:
    write_manifest_atomic(out_dir / "builder_state.json", state)
    train_shards = sorted(p.name for p in out_dir.glob("train_*.bin"))
    val_shards = sorted(p.name for p in out_dir.glob("val_*.bin"))
    write_manifest_atomic(
        out_dir / "manifest.json",
        {
            "mode": args.mode,
            "source": source,
            "record_bytes": 80,
            "train_positions": state["train_written"],
            "val_positions": state["val_written"],
            "eval_puzzles_saved": state["eval_puzzles_saved"],
            "train_shards": train_shards,
            "val_shards": val_shards,
            "filters": {
                "min_depth": args.min_depth,
                "min_rating": args.min_rating,
                "min_popularity": args.min_popularity,
                "min_plays": args.min_plays,
                "min_elo": args.min_elo,
                "val_ratio": args.val_ratio,
            },
            "completed": state["completed"],
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        },
    )


def main() -> None:
    p = argparse.ArgumentParser(description="Arl-2 Unified Streaming Dataset Builder (80B/pos)")
    p.add_argument("--mode", choices=["eval", "puzzles", "games", "eval-parquet", "fishtest"], required=True)
    p.add_argument("--source", type=str, default=None, help="HTTP URL, HF dataset ID, or local .zst path.")
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--max-positions", type=int, default=5_000_000)
    p.add_argument("--shard-size", type=int, default=500_000)
    p.add_argument("--val-ratio", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    # Eval DB / Parquet filters
    p.add_argument("--min-depth", type=int, default=22)
    p.add_argument("--multipv-tau", type=float, default=80.0)
    p.add_argument("--dead-pos-keep", type=float, default=0.15)
    p.add_argument("--start-parquet", type=int, default=3)
    p.add_argument("--end-parquet", type=int, default=20)
    p.add_argument("--endgame-pieces", type=int, default=10)
    p.add_argument("--only-move-gap", type=float, default=120.0)
    p.add_argument("--flat-keep", type=float, default=0.75)
    # Periodic HF sync (protects multi-hour CPU builds)
    p.add_argument("--hf-sync-repo", type=str, default=None)
    p.add_argument("--hf-sync-dir", type=str, default=None)
    p.add_argument("--hf-sync-every-shards", type=int, default=20)
    # Puzzle filters
    p.add_argument("--min-rating", type=int, default=1100)
    p.add_argument("--min-popularity", type=int, default=70)
    p.add_argument("--min-plays", type=int, default=50)
    p.add_argument("--sharp-upsample", type=int, default=2)
    p.add_argument("--eval-puzzles-count", type=int, default=5000)
    # Game filters
    p.add_argument("--min-elo", type=int, default=2200)
    p.add_argument("--min-base-time", type=int, default=180)
    p.add_argument("--max-blunder-cp", type=float, default=100.0)
    args = p.parse_args()

    source = args.source or DEFAULT_SOURCES.get(args.mode)
    if not source:
        raise SystemExit("--source is required for --mode games")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    state_path = out_dir / "builder_state.json"
    state = _load_state(state_path) if args.resume else _load_state(out_dir / "__nonexistent__")

    if state.get("completed") and (state["train_written"] + state["val_written"]) >= args.max_positions:
        print(f"[Builder] Already completed in {out_dir} ({state['train_written']} train / {state['val_written']} val).")
        return

    train_writer = ShardWriterV2(out_dir, prefix="train", shard_size=args.shard_size)
    val_writer = ShardWriterV2(out_dir, prefix="val", shard_size=max(50_000, args.shard_size // 5))
    train_writer.shard_idx = int(state.get("train_shard_idx", 0))
    val_writer.shard_idx = int(state.get("val_shard_idx", 0))

    stop = False

    def _sigint(_s, _f):
        nonlocal stop
        stop = True
        print("\n[Builder] SIGINT received! Flushing shards safely...", flush=True)

    signal.signal(signal.SIGINT, _sigint)

    val_mod = max(1, int(round(args.val_ratio * 1000)))
    skip_rows = int(state.get("rows_scanned", 0)) if args.resume else 0
    rng = random.Random(args.seed + skip_rows)
    t0 = time.monotonic()
    last_log = t0

    eval_puz_path = out_dir / "eval_puzzles.jsonl"
    eval_puz_fh = None
    if args.mode == "puzzles" and state["eval_puzzles_saved"] < args.eval_puzzles_count:
        eval_puz_fh = eval_puz_path.open("a", encoding="utf-8")

    uploaded_shards: set[str] = set()
    if args.resume:
        uploaded_shards.update(state.get("uploaded_shards", []))

    print(
        f"[Builder] mode={args.mode} | source={source} | out={out_dir} | "
        f"target={args.max_positions:,} | skip_rows={skip_rows:,} | workers={args.workers}",
        flush=True,
    )

    try:
        if args.mode == "eval-parquet":
            from huggingface_hub import hf_hub_download

            start_pq = int(state.get("parquet_idx", args.start_parquet)) if args.resume else args.start_parquet
            start_rg = int(state.get("row_group_idx", 0)) if args.resume else 0
            last_sync_shard_count = train_writer.shard_idx + val_writer.shard_idx
            token = os.environ.get("HF_TOKEN") or None

            with ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
                for pq_idx in range(start_pq, args.end_parquet):
                    if stop:
                        break
                    pq_name = f"data/data_{pq_idx:04d}.parquet"
                    print(f"[Parquet] Downloading {source}/{pq_name}...", flush=True)
                    with tempfile.TemporaryDirectory() as td:
                        local_pq = hf_hub_download(
                            repo_id=source,
                            filename=pq_name,
                            repo_type="dataset",
                            local_dir=td,
                            token=token,
                        )
                        rg_start = start_rg if pq_idx == start_pq else 0
                        for rg_idx, groups in iter_parquet_row_groups(
                            local_pq,
                            start_row_group=rg_start,
                            min_depth=args.min_depth,
                        ):
                            if stop:
                                break
                            state["parquet_idx"] = pq_idx
                            state["row_group_idx"] = rg_idx + 1
                            if not groups:
                                continue
                            n_workers = max(1, args.workers)
                            chunk_size = max(1, (len(groups) + n_workers - 1) // n_workers)
                            tasks = [
                                (
                                    groups[i : i + chunk_size],
                                    args.min_depth,
                                    args.multipv_tau,
                                    args.dead_pos_keep,
                                    args.endgame_pieces,
                                    args.only_move_gap,
                                    args.flat_keep,
                                    args.seed + pq_idx * 100003 + rg_idx * 97 + i,
                                )
                                for i in range(0, len(groups), chunk_size)
                            ]
                            tr_bytes: list[bytes] = []
                            va_bytes: list[bytes] = []
                            for chunk_out in pool.map(_worker_parse_parquet, tasks):
                                for fen_h, rec_b in chunk_out:
                                    if (fen_h % 1000) < val_mod:
                                        va_bytes.append(rec_b)
                                    else:
                                        tr_bytes.append(rec_b)
                            if tr_bytes:
                                train_writer.add(np.frombuffer(b"".join(tr_bytes), dtype=SAMPLE_V2_DTYPE).copy())
                                state["train_written"] += len(tr_bytes)
                            if va_bytes:
                                val_writer.add(np.frombuffer(b"".join(va_bytes), dtype=SAMPLE_V2_DTYPE).copy())
                                state["val_written"] += len(va_bytes)
                            state["rows_scanned"] += len(groups)

                            total_kept = state["train_written"] + state["val_written"]
                            if time.monotonic() - last_log >= 10.0:
                                elapsed = max(1e-3, time.monotonic() - t0)
                                print(
                                    f"[Parquet] pq={pq_idx:04d} rg={rg_idx} | kept={total_kept:,}/{args.max_positions:,} "
                                    f"(tr={state['train_written']:,}, va={state['val_written']:,}) | {total_kept/elapsed:.0f} pos/s",
                                    flush=True,
                                )
                                last_log = time.monotonic()

                            cur_shards = train_writer.shard_idx + val_writer.shard_idx
                            if args.hf_sync_repo and (cur_shards - last_sync_shard_count) >= args.hf_sync_every_shards:
                                state["train_shard_idx"] = train_writer.shard_idx
                                state["val_shard_idx"] = val_writer.shard_idx
                                state["uploaded_shards"] = sorted(uploaded_shards)
                                _save_state_and_manifest(out_dir, args, state, train_writer, val_writer, source)
                                _hf_sync_new_shards(out_dir, args.hf_sync_repo, args.hf_sync_dir or str(out_dir), uploaded_shards)
                                state["uploaded_shards"] = sorted(uploaded_shards)
                                last_sync_shard_count = cur_shards

                            if total_kept >= args.max_positions:
                                state["completed"] = True
                                break
                        if state["completed"] or stop:
                            break
                    # Reset row_group_idx cleanly when advancing to next parquet file
                    if not stop and not state["completed"]:
                        state["parquet_idx"] = pq_idx + 1
                        state["row_group_idx"] = 0

        elif args.mode == "fishtest":
            from huggingface_hub import hf_hub_url

            print(f"[Fishtest] Listing .pgn.gz files in {source} (newest first)...", flush=True)
            all_files = list_fishtest_pgn_files(source)
            start_idx = int(state.get("file_idx", 0)) if args.resume else 0
            last_sync_shard_count = train_writer.shard_idx + val_writer.shard_idx
            n_workers = max(1, args.workers)
            print(f"[Fishtest] Found {len(all_files):,} archives; starting at idx={start_idx} | workers={n_workers}", flush=True)

            def _flush_wave(wave: list[list[str]], f_idx: int, wave_idx: int, parse_pool: ProcessPoolExecutor) -> None:
                nonlocal last_log, last_sync_shard_count
                tasks = [
                    (
                        games_chunk,
                        args.min_depth,
                        args.dead_pos_keep,
                        args.endgame_pieces,
                        args.val_ratio,
                        args.seed + f_idx * 10007 + wave_idx * 97 + c_i,
                    )
                    for c_i, games_chunk in enumerate(wave)
                ]
                tr_bytes: list[bytes] = []
                va_bytes: list[bytes] = []
                for tr_list, va_list in parse_pool.map(_worker_parse_fishtest_chunk, tasks):
                    tr_bytes.extend(tr_list)
                    va_bytes.extend(va_list)

                if tr_bytes:
                    train_writer.add(np.frombuffer(b"".join(tr_bytes), dtype=SAMPLE_V2_DTYPE).copy())
                    state["train_written"] += len(tr_bytes)
                if va_bytes:
                    val_writer.add(np.frombuffer(b"".join(va_bytes), dtype=SAMPLE_V2_DTYPE).copy())
                    state["val_written"] += len(va_bytes)

                total_kept = state["train_written"] + state["val_written"]
                if time.monotonic() - last_log >= 10.0 or total_kept >= args.max_positions:
                    elapsed = max(1e-3, time.monotonic() - t0)
                    print(
                        f"[Fishtest] file={f_idx+1}/{len(all_files):,} wave={wave_idx} | kept={total_kept:,}/{args.max_positions:,} "
                        f"(tr={state['train_written']:,}, va={state['val_written']:,}) | {total_kept/elapsed:.0f} pos/s",
                        flush=True,
                    )
                    last_log = time.monotonic()

                cur_shards = train_writer.shard_idx + val_writer.shard_idx
                if args.hf_sync_repo and (cur_shards - last_sync_shard_count) >= args.hf_sync_every_shards:
                    state["train_shard_idx"] = train_writer.shard_idx
                    state["val_shard_idx"] = val_writer.shard_idx
                    state["uploaded_shards"] = sorted(uploaded_shards)
                    _save_state_and_manifest(out_dir, args, state, train_writer, val_writer, source)
                    _hf_sync_new_shards(out_dir, args.hf_sync_repo, args.hf_sync_dir or str(out_dir), uploaded_shards)
                    state["uploaded_shards"] = sorted(uploaded_shards)
                    last_sync_shard_count = cur_shards

                if total_kept >= args.max_positions:
                    state["completed"] = True

            with ProcessPoolExecutor(max_workers=n_workers) as parse_pool:
                for f_idx in range(start_idx, len(all_files)):
                    if stop or state["completed"]:
                        break
                    fn = all_files[f_idx]
                    print(f"[Fishtest] Downloading [{f_idx+1}] {fn}...", flush=True)
                    blob = _download_bytes(hf_hub_url(source, fn, repo_type="dataset"))
                    wave: list[list[str]] = []
                    wave_idx = 0
                    for games_chunk in iter_fishtest_game_chunks(blob, chunk_size=256):
                        if stop or state["completed"]:
                            break
                        wave.append(games_chunk)
                        if len(wave) >= n_workers:
                            _flush_wave(wave, f_idx, wave_idx, parse_pool)
                            wave = []
                            wave_idx += 1
                    if wave and not stop and not state["completed"]:
                        _flush_wave(wave, f_idx, wave_idx, parse_pool)
                    del blob
                    if not stop:
                        state["file_idx"] = f_idx + 1
                        state["rows_scanned"] = state["file_idx"]

        else:
            with open_zst_text_stream(source) as text_stream:
                if args.mode == "eval":
                    for row_idx, line in enumerate(text_stream):
                        if stop:
                            break
                        if row_idx < skip_rows:
                            continue
                        state["rows_scanned"] = row_idx + 1
                        if not line.strip():
                            continue
                        try:
                            obj = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        parsed = parse_eval_db_record_v2(
                            obj,
                            min_depth=args.min_depth,
                            multipv_tau=args.multipv_tau,
                            dead_pos_keep=args.dead_pos_keep,
                            rng=rng,
                        )
                        if parsed is None:
                            continue
                        board, rec = parsed
                        is_val = (canonical_fen_hash(board) % 1000) < val_mod
                        if is_val:
                            val_writer.add(rec)
                            state["val_written"] += 1
                        else:
                            train_writer.add(rec)
                            state["train_written"] += 1

                        total_kept = state["train_written"] + state["val_written"]
                        if time.monotonic() - last_log >= 10.0:
                            elapsed = max(1e-3, time.monotonic() - t0)
                            print(
                                f"[Eval] scanned={state['rows_scanned']:,} | kept={total_kept:,}/{args.max_positions:,} "
                                f"(tr={state['train_written']:,}, va={state['val_written']:,}) | {total_kept/elapsed:.0f} pos/s",
                                flush=True,
                            )
                            last_log = time.monotonic()
                        if total_kept >= args.max_positions:
                            state["completed"] = True
                            break

                elif args.mode == "puzzles":
                    reader = csv.DictReader(text_stream)
                    for row_idx, row in enumerate(reader):
                        if stop:
                            break
                        if row_idx < skip_rows:
                            continue
                        state["rows_scanned"] = row_idx + 1

                        # Hold out high-quality puzzles strictly for bench_puzzles.py (never enter train!)
                        if (
                            eval_puz_fh is not None
                            and state["eval_puzzles_saved"] < args.eval_puzzles_count
                        ):
                            try:
                                rt = int(row.get("Rating") or 0)
                                pop = int(row.get("Popularity") or 0)
                                plays = int(row.get("NbPlays") or 0)
                            except ValueError:
                                rt = pop = plays = 0
                            if rt >= 1400 and pop >= 85 and plays >= 100 and (row_idx % 17 == 0):
                                eval_puz_fh.write(json.dumps(row) + "\n")
                                state["eval_puzzles_saved"] += 1
                                if state["eval_puzzles_saved"] >= args.eval_puzzles_count:
                                    eval_puz_fh.flush()
                                    eval_puz_fh.close()
                                    eval_puz_fh = None
                                continue

                        items = parse_puzzle_row_v2(
                            row,
                            min_rating=args.min_rating,
                            min_popularity=args.min_popularity,
                            min_plays=args.min_plays,
                            sharp_upsample=args.sharp_upsample,
                        )
                        for board, rec, weight in items:
                            is_val = (canonical_fen_hash(board) % 1000) < val_mod
                            if is_val:
                                val_writer.add(rec)
                                state["val_written"] += 1
                            else:
                                for _ in range(weight):
                                    train_writer.add(rec)
                                    state["train_written"] += 1

                        total_kept = state["train_written"] + state["val_written"]
                        if time.monotonic() - last_log >= 10.0:
                            elapsed = max(1e-3, time.monotonic() - t0)
                            print(
                                f"[Puzzles] scanned={state['rows_scanned']:,} | kept={total_kept:,}/{args.max_positions:,} "
                                f"(eval_heldout={state['eval_puzzles_saved']}) | {total_kept/elapsed:.0f} pos/s",
                                flush=True,
                            )
                            last_log = time.monotonic()
                        if total_kept >= args.max_positions:
                            state["completed"] = True
                            break

                elif args.mode == "games":
                    for g_idx, recs in iter_games_v2_zst(
                        text_stream,
                        min_elo=args.min_elo,
                        min_base_time_sec=args.min_base_time,
                        max_blunder_cp=args.max_blunder_cp,
                        dead_pos_keep=args.dead_pos_keep,
                        seed=args.seed,
                    ):
                        if stop:
                            break
                        state["rows_scanned"] = g_idx + 1
                        is_val = (g_idx % 1000) < val_mod
                        for rec in recs:
                            if is_val:
                                val_writer.add(rec)
                                state["val_written"] += 1
                            else:
                                train_writer.add(rec)
                                state["train_written"] += 1

                        total_kept = state["train_written"] + state["val_written"]
                        if time.monotonic() - last_log >= 10.0:
                            elapsed = max(1e-3, time.monotonic() - t0)
                            print(
                                f"[Games] games={state['rows_scanned']:,} | kept={total_kept:,}/{args.max_positions:,} | {total_kept/elapsed:.0f} pos/s",
                                flush=True,
                            )
                            last_log = time.monotonic()
                        if total_kept >= args.max_positions:
                            state["completed"] = True
                            break
    finally:
        if eval_puz_fh is not None:
            eval_puz_fh.flush()
            eval_puz_fh.close()
        train_writer.close()
        val_writer.close()
        state["train_shard_idx"] = train_writer.shard_idx
        state["val_shard_idx"] = val_writer.shard_idx
        state["uploaded_shards"] = sorted(uploaded_shards)
        _save_state_and_manifest(out_dir, args, state, train_writer, val_writer, source)
        _hf_sync_new_shards(out_dir, args.hf_sync_repo, args.hf_sync_dir or str(out_dir), uploaded_shards, force_manifest=True)
        state["uploaded_shards"] = sorted(uploaded_shards)
        _save_state_and_manifest(out_dir, args, state, train_writer, val_writer, source)
        print(
            f"[Builder] Saved state -> train={state['train_written']:,}, "
            f"val={state['val_written']:,}, eval_puzzles={state['eval_puzzles_saved']}, "
            f"completed={state['completed']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
