"""High-purity streaming parser for Lichess Tactical Puzzles (.csv.zst) into 80-byte Arl-2 records.

Quality gates:
  - Popularity >= min_popularity (default 70) to drop disputed / noisy puzzles
  - NbPlays >= min_plays (default 50) to ensure reliable ratings
  - Rating >= min_rating (Stage A: 1100, Stage B Annealing: 1800)
  - Steps through EVERY player move in the forcing solution sequence (not just move 1!)
  - Records the forced opponent reply (`reply_move`) after each player move
  - Computes an upsample weight (2x for sharp tactical & endgame themes)
"""

from __future__ import annotations

import csv
import io
from pathlib import Path
from typing import Any, Iterator

import chess
import numpy as np

from ..encoding.board import MASKED_MOVE, SOURCE_PUZZLE, pack_sample_v2
from ..encoding.moves import encode_move
from ..encoding.wdl import eval_to_wdl

SHARP_THEMES: frozenset[str] = frozenset(
    {
        "mateIn2",
        "mateIn3",
        "mateIn4",
        "mateIn5",
        "sacrifice",
        "quietMove",
        "pin",
        "fork",
        "skewer",
        "discoveredAttack",
        "deflection",
        "attraction",
        "zugzwang",
        "endgame",
        "promotion",
        "underPromotion",
    }
)


def parse_puzzle_row_v2(
    row: dict[str, Any],
    *,
    min_rating: int = 1100,
    min_popularity: int = 70,
    min_plays: int = 50,
    sharp_upsample: int = 2,
) -> list[tuple[chess.Board, np.ndarray, int]]:
    """Parse one Lichess puzzle CSV row into [(board, 80B_rec, repeat_weight), ...]."""
    try:
        rating = int(row.get("Rating") or 0)
        popularity = int(row.get("Popularity") or 0)
        nb_plays = int(row.get("NbPlays") or 0)
    except (TypeError, ValueError):
        return []

    if rating < min_rating or popularity < min_popularity or nb_plays < min_plays:
        return []

    fen = str(row.get("FEN") or "").strip()
    moves_str = str(row.get("Moves") or "").strip()
    if not fen or not moves_str:
        return []

    moves_uci = moves_str.split()
    # Lichess format: moves[0] is the opponent's blunder, moves[1], moves[3], ... are player's best moves
    if len(moves_uci) < 2:
        return []

    try:
        board = chess.Board(fen)
        opp_blunder = chess.Move.from_uci(moves_uci[0])
        if opp_blunder not in board.legal_moves:
            return []
        board.push(opp_blunder)
    except ValueError:
        return []

    themes_raw = set(str(row.get("Themes") or "").split())
    weight = sharp_upsample if (themes_raw & SHARP_THEMES) else 1
    is_mate_puzzle = any(t.startswith("mateIn") or t == "mate" for t in themes_raw)

    samples: list[tuple[chess.Board, np.ndarray, int]] = []
    # Step through remaining moves starting at index 1 (player's turn)
    for i in range(1, len(moves_uci)):
        try:
            mv = chess.Move.from_uci(moves_uci[i])
        except ValueError:
            break
        if mv not in board.legal_moves:
            break

        is_player_turn = (i % 2) == 1
        if is_player_turn:
            snap = board.copy(stack=False)
            m_idx = encode_move(mv, snap.turn)
            reply_idx = MASKED_MOVE
            if i + 1 < len(moves_uci):
                tmp = snap.copy(stack=False)
                tmp.push(mv)
                try:
                    rep_mv = chess.Move.from_uci(moves_uci[i + 1])
                    if rep_mv in tmp.legal_moves:
                        reply_idx = encode_move(rep_mv, tmp.turn)
                except ValueError:
                    reply_idx = MASKED_MOVE

            # Winning tactical target: mate or clear winning advantage for solver side
            remaining_plies = len(moves_uci) - i
            if is_mate_puzzle:
                mate_stm = max(1, (remaining_plies + 1) // 2)
                wdl = eval_to_wdl(None, mate_stm)
                cp_stm = 9000.0
            else:
                wdl = (0.90, 0.08, 0.02)
                cp_stm = 450.0

            rec = pack_sample_v2(
                snap,
                move1=m_idx,
                wdl=wdl,
                move2=MASKED_MOVE,
                move3=MASKED_MOVE,
                reply_move=reply_idx,
                p1=255,
                p2=0,
                p3=0,
                moves_left=min(254, remaining_plies),
                eval_depth=28,
                cp_stm=cp_stm,
                puzzle_elo=rating,
                repetition=0,
                source_type=SOURCE_PUZZLE,
            )
            samples.append((snap, rec, weight))

        board.push(mv)

    return samples


def iter_puzzles_v2_zst(
    source_path: str | Path,
    *,
    min_rating: int = 1100,
    min_popularity: int = 70,
    min_plays: int = 50,
    sharp_upsample: int = 2,
) -> Iterator[tuple[chess.Board, np.ndarray, int]]:
    """Stream local lichess_db_puzzle.csv.zst without extracting raw CSV to disk."""
    import zstandard as zstd

    dctx = zstd.ZstdDecompressor()
    with Path(source_path).open("rb") as fh:
        with dctx.stream_reader(fh) as reader:
            text_stream = io.TextIOWrapper(reader, encoding="utf-8", errors="replace", newline="")
            dict_reader = csv.DictReader(text_stream)
            for row in dict_reader:
                for item in parse_puzzle_row_v2(
                    row,
                    min_rating=min_rating,
                    min_popularity=min_popularity,
                    min_plays=min_plays,
                    sharp_upsample=sharp_upsample,
                ):
                    yield item
