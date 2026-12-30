"""Streaming parser for official Stockfish Fishtest PGN archives (.pgn.gz).

Source repo: `official-stockfish/fishtest_pgns` (public Hugging Face dataset).
Contains genuine ~3,500-3,650 Elo Stockfish vs Stockfish games with engine
evaluations and real game length for `moves_left` (MLH).

CRITICAL SIGN CONVENTION (verified against 2026-12-25 Fishtest PGNs):
Cutechess/Fishtest move comments `{+0.74/26 4.611s}` and `{-0.72/25 7.324s}`
are ALREADY from the mover's (side-to-move) perspective. Do NOT flip the sign
for Black moves.
"""

from __future__ import annotations

import gzip
import io
import random
import re
from typing import Any, Iterator

import chess
import chess.pgn
import numpy as np

from ..encoding.board import MASKED_MOVE, SOURCE_EVAL, pack_sample_v2
from ..encoding.moves import encode_move
from ..encoding.wdl import compute_board_material, eval_to_wdl

_FISHTEST_COMMENT_RE = re.compile(r"([+-]?(?:\d+\.\d+|\d+|M\d+))/(\d+)")
_VALID_RESULTS = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}


def parse_fishtest_comment(comment: str) -> tuple[float | None, int | None, int] | None:
    """Parse `{+0.74/26 4.611s}` or `{+M7/35 1.2s}` into (cp_stm, mate_stm, depth).

    Returns None for `{book}` or malformed comments.
    """
    if not comment or "book" in comment.lower():
        return None
    m = _FISHTEST_COMMENT_RE.search(comment)
    if not m:
        return None
    score_s, depth_s = m.group(1), m.group(2)
    depth = int(depth_s)
    if "M" in score_s:
        sign = -1 if score_s.startswith("-") else 1
        mag_s = score_s.lstrip("+-").lstrip("M")
        try:
            mate_n = int(mag_s)
        except ValueError:
            return None
        return None, sign * mate_n, depth
    try:
        pawns = float(score_s)
    except ValueError:
        return None
    cp_stm = max(-10000.0, min(10000.0, pawns * 100.0))
    return cp_stm, None, depth


def parse_fishtest_game_v2(
    game_text: str,
    *,
    min_depth: int = 20,
    dead_pos_keep: float = 0.20,
    endgame_pieces: int = 10,
    rng: random.Random | None = None,
) -> list[tuple[chess.Board, np.ndarray]]:
    """Parse a single Fishtest PGN game into a list of (board, 80-byte record)."""
    try:
        game = chess.pgn.read_game(io.StringIO(game_text))
    except Exception:
        return []
    if game is None:
        return []

    res_str = str(game.headers.get("Result") or "").strip()
    if res_str not in _VALID_RESULTS:
        return []
    white_score = _VALID_RESULTS[res_str]

    # Collect main-line plies first so real moves_left is exact
    board = game.board()
    plies: list[tuple[chess.Board, chess.Move, str]] = []
    node = game
    while node.variations:
        nxt = node.variations[0]
        mv = nxt.move
        if mv not in board.legal_moves:
            break
        plies.append((board.copy(stack=False), mv, nxt.comment or ""))
        board.push(mv)
        node = nxt

    total_plies = len(plies)
    if total_plies < 8:
        return []

    out: list[tuple[chess.Board, np.ndarray]] = []
    rgen = rng if rng is not None else random
    for i, (b, mv, comment) in enumerate(plies):
        parsed = parse_fishtest_comment(comment)
        if parsed is None:
            continue
        cp_stm, mate_stm, depth = parsed
        if depth < min_depth:
            continue

        # Decide keep/skip: keep 100% of playable endgames (<= endgame_pieces)
        n_pieces = len(b.piece_map())
        is_endgame = n_pieces <= endgame_pieces and (
            mate_stm is None and cp_stm is not None and abs(cp_stm) <= 1500.0
        )
        is_dead = (mate_stm is not None) or (cp_stm is not None and abs(cp_stm) > 1000.0)
        if is_dead and not is_endgame and dead_pos_keep < 1.0:
            if rgen.random() > dead_pos_keep:
                continue

        turn = b.turn
        move1 = encode_move(mv, turn)
        reply_idx = MASKED_MOVE
        if i + 1 < total_plies:
            b_after, next_mv, _ = plies[i + 1]
            if next_mv in b_after.legal_moves:
                reply_idx = encode_move(next_mv, b_after.turn)

        mat = compute_board_material(b)
        wdl_sf = np.array(eval_to_wdl(cp_stm, mate_stm, material=mat), dtype=np.float32)
        if white_score == 1.0:
            wdl_out = np.array([1.0, 0.0, 0.0], dtype=np.float32) if turn == chess.WHITE else np.array([0.0, 0.0, 1.0], dtype=np.float32)
        elif white_score == 0.0:
            wdl_out = np.array([0.0, 0.0, 1.0], dtype=np.float32) if turn == chess.WHITE else np.array([1.0, 0.0, 0.0], dtype=np.float32)
        else:
            wdl_out = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        wdl = 0.80 * wdl_sf + 0.20 * wdl_out
        wdl_sum = float(wdl.sum())
        if wdl_sum > 0.0:
            wdl = wdl / wdl_sum

        cp_store = cp_stm
        if cp_store is None and mate_stm is not None:
            cp_store = 9000.0 if mate_stm > 0 else -9000.0
        moves_left = min(250, max(1, total_plies - i))

        # Use SOURCE_EVAL so high-depth Fishtest (depth >= 28) enters Stage B annealing
        # while retaining exact real moves_left for MLH training.
        rec = pack_sample_v2(
            b,
            move1=move1,
            move2=MASKED_MOVE,
            move3=MASKED_MOVE,
            reply_move=reply_idx,
            p1=255,
            p2=0,
            p3=0,
            wdl=wdl,
            eval_depth=depth,
            cp_stm=cp_store,
            moves_left=moves_left,
            source_type=SOURCE_EVAL,
        )
        out.append((b, rec))
    return out


def iter_fishtest_game_chunks(
    raw_gz: bytes,
    *,
    chunk_size: int = 256,
) -> Iterator[list[str]]:
    """Stream-decompress a `.pgn.gz` archive line-by-line into small lists of PGN games.

    Avoids decompressing multi-hundred-MB archives into RAM at once.
    """
    chunk_n = max(1, int(chunk_size))
    games: list[str] = []
    cur: list[str] = []
    try:
        with gzip.GzipFile(fileobj=io.BytesIO(raw_gz), mode="rb") as gz:
            with io.TextIOWrapper(gz, encoding="utf-8", errors="replace", newline="") as fh:
                for line in fh:
                    if line.startswith('[Event "') and cur:
                        game_str = "".join(cur)
                        if "[Result " in game_str:
                            games.append(game_str)
                            if len(games) >= chunk_n:
                                yield games
                                games = []
                        cur = [line]
                    else:
                        cur.append(line)
        if cur:
            game_str = "".join(cur)
            if "[Result " in game_str:
                games.append(game_str)
        if games:
            yield games
    except Exception:
        if games:
            yield games


def parse_fishtest_game_chunk(
    games: list[str],
    *,
    min_depth: int = 20,
    dead_pos_keep: float = 0.20,
    endgame_pieces: int = 10,
    val_ratio: float = 0.05,
    seed: int = 42,
) -> tuple[list[bytes], list[bytes]]:
    """Parse a small batch of PGN game strings with game-level 95/5 split into (train, val)."""
    rng = random.Random(seed)
    val_mod = int(val_ratio * 10_000)
    train_recs: list[bytes] = []
    val_recs: list[bytes] = []

    for idx, game_text in enumerate(games):
        if "[Result " not in game_text:
            continue
        samples = parse_fishtest_game_v2(
            game_text,
            min_depth=min_depth,
            dead_pos_keep=dead_pos_keep,
            endgame_pieces=endgame_pieces,
            rng=rng,
        )
        if not samples:
            continue
        # Game-level split: zero leakage across plies of the same game
        is_val = (hash((seed, idx, samples[0][0].fen())) % 10_000) < val_mod
        target = val_recs if is_val else train_recs
        for _, rec in samples:
            target.append(rec.tobytes())
    return train_recs, val_recs


def parse_fishtest_pgn_gz_bytes(
    raw_gz: bytes,
    *,
    min_depth: int = 20,
    dead_pos_keep: float = 0.20,
    endgame_pieces: int = 10,
    val_ratio: float = 0.05,
    seed: int = 42,
) -> tuple[list[bytes], list[bytes]]:
    """Decompress one `.pgn.gz` archive and split at the GAME level into (train, val) 80B records."""
    train_recs: list[bytes] = []
    val_recs: list[bytes] = []
    for c_idx, chunk in enumerate(iter_fishtest_game_chunks(raw_gz, chunk_size=256)):
        tr, va = parse_fishtest_game_chunk(
            chunk,
            min_depth=min_depth,
            dead_pos_keep=dead_pos_keep,
            endgame_pieces=endgame_pieces,
            val_ratio=val_ratio,
            seed=seed + c_idx * 1009,
        )
        train_recs.extend(tr)
        val_recs.extend(va)
    return train_recs, val_recs


def list_fishtest_pgn_files(repo_id: str = "official-stockfish/fishtest_pgns") -> list[str]:
    """Return `.pgn.gz` file paths sorted newest-first (latest 2026 Stockfish dev games first)."""
    from huggingface_hub import HfApi

    api = HfApi()
    info = api.dataset_info(repo_id)
    files = [s.rfilename for s in info.siblings if s.rfilename.endswith(".pgn.gz")]
    files.sort(reverse=True)
    return files
