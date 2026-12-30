"""Exact 1,858 canonical chess move vocabulary and Attention Policy indices.

All moves are encoded from the perspective of the side to move (when Black is to move,
squares are vertically mirrored via ``sq ^ 56`` so promotions always go rank 7 -> rank 8).
"""

from __future__ import annotations

import chess
import numpy as np

NUM_MOVES = 1858

_QUEEN_DIRS: tuple[tuple[int, int], ...] = (
    (0, 1),
    (0, -1),
    (1, 0),
    (-1, 0),
    (1, 1),
    (-1, 1),
    (1, -1),
    (-1, -1),
)

_KNIGHT_JUMPS: tuple[tuple[int, int], ...] = (
    (1, 2), (2, 1), (2, -1), (1, -2),
    (-1, -2), (-2, -1), (-2, 1), (-1, 2),
)

_UNDERPROMOS: tuple[tuple[str, int], ...] = (
    ("n", 0),
    ("b", 1),
    ("r", 2),
)


def mirror_square(sq: int) -> int:
    """Flip a square vertically (rank 1 <-> rank 8), keeping the file unchanged."""
    return sq ^ 56


def _build_move_tables():
    idx_to_move: list[tuple[int, int, int | None]] = []
    from_squares: list[int] = []
    to_squares: list[int] = []
    underpromo_move_indices: list[int] = []
    underpromo_file_indices: list[int] = []
    underpromo_type_indices: list[int] = []

    promo_char_to_piece = {"n": chess.KNIGHT, "b": chess.BISHOP, "r": chess.ROOK}

    # 1) 1,456 queen-like sliding moves (includes queen promotions as promo=None)
    for from_sq in range(64):
        f0 = from_sq & 7
        r0 = from_sq >> 3
        for df, dr in _QUEEN_DIRS:
            for dist in range(1, 8):
                f1 = f0 + df * dist
                r1 = r0 + dr * dist
                if 0 <= f1 < 8 and 0 <= r1 < 8:
                    to_sq = (r1 << 3) | f1
                    idx_to_move.append((from_sq, to_sq, None))
                    from_squares.append(from_sq)
                    to_squares.append(to_sq)

    # 2) 336 knight moves
    for from_sq in range(64):
        f0 = from_sq & 7
        r0 = from_sq >> 3
        for df, dr in _KNIGHT_JUMPS:
            f1 = f0 + df
            r1 = r0 + dr
            if 0 <= f1 < 8 and 0 <= r1 < 8:
                to_sq = (r1 << 3) | f1
                idx_to_move.append((from_sq, to_sq, None))
                from_squares.append(from_sq)
                to_squares.append(to_sq)

    # 3) 66 underpromotions (canonical rank 6 -> rank 7)
    for f0 in range(8):
        from_sq = (6 << 3) | f0
        for df in (-1, 0, 1):
            f1 = f0 + df
            if 0 <= f1 < 8:
                to_sq = (7 << 3) | f1
                for pchar, ptype_idx in _UNDERPROMOS:
                    move_idx = len(idx_to_move)
                    idx_to_move.append((from_sq, to_sq, promo_char_to_piece[pchar]))
                    from_squares.append(from_sq)
                    to_squares.append(to_sq)
                    underpromo_move_indices.append(move_idx)
                    underpromo_file_indices.append(f1)
                    underpromo_type_indices.append(ptype_idx)

    if len(idx_to_move) != NUM_MOVES:
        raise RuntimeError(f"Expected {NUM_MOVES} canonical moves, got {len(idx_to_move)}")

    move_to_idx: dict[tuple[int, int, int | None], int] = {
        key: idx for idx, key in enumerate(idx_to_move)
    }
    return (
        tuple(idx_to_move),
        move_to_idx,
        np.asarray(from_squares, dtype=np.int64),
        np.asarray(to_squares, dtype=np.int64),
        np.asarray(underpromo_move_indices, dtype=np.int64),
        np.asarray(underpromo_file_indices, dtype=np.int64),
        np.asarray(underpromo_type_indices, dtype=np.int64),
    )


(
    IDX_TO_MOVE,
    MOVE_TO_IDX,
    MOVE_FROM_SQUARES,
    MOVE_TO_SQUARES,
    UNDERPROMO_MOVE_INDICES,
    UNDERPROMO_FILE_INDICES,
    UNDERPROMO_TYPE_INDICES,
) = _build_move_tables()


def encode_move(move: chess.Move, turn: chess.Color) -> int:
    """Encode a legal chess.Move into canonical index 0..1857."""
    from_sq = move.from_square
    to_sq = move.to_square
    if turn == chess.BLACK:
        from_sq = mirror_square(from_sq)
        to_sq = mirror_square(to_sq)
    promo = move.promotion if move.promotion in (chess.KNIGHT, chess.BISHOP, chess.ROOK) else None
    key = (from_sq, to_sq, promo)
    idx = MOVE_TO_IDX.get(key)
    if idx is None:
        raise ValueError(f"Cannot encode move {move.uci()} (canonical={key}) for turn={turn}")
    return idx


def decode_move(idx: int, turn: chess.Color, board: chess.Board | None = None) -> chess.Move:
    """Decode canonical index 0..1857 back into a chess.Move."""
    from_sq, to_sq, promo = IDX_TO_MOVE[int(idx)]
    orig_from = mirror_square(from_sq) if turn == chess.BLACK else from_sq
    orig_to = mirror_square(to_sq) if turn == chess.BLACK else to_sq

    if promo is None and (from_sq >> 3) == 6 and (to_sq >> 3) == 7 and board is not None:
        piece = board.piece_at(orig_from)
        if piece is not None and piece.piece_type == chess.PAWN:
            promo = chess.QUEEN
    return chess.Move(orig_from, orig_to, promotion=promo)


def legal_move_mask(board: chess.Board) -> np.ndarray:
    """Return a boolean mask of shape (1858,) over canonical legal moves."""
    mask = np.zeros(NUM_MOVES, dtype=np.bool_)
    turn = board.turn
    for move in board.legal_moves:
        mask[encode_move(move, turn)] = True
    return mask
