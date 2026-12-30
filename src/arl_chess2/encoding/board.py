"""Canonical 24-channel tactical board encoding and exact 80-byte binary record format.

SAMPLE_V2_DTYPE layout (80 bytes exact):
  pieces      uint8[32]   (32B)  64 squares x 4-bit nibble (canonical orientation)
  own_atk     uint64       (8B)  bitboard of squares attacked by side-to-move (canonical)
  opp_atk     uint64       (8B)  bitboard of squares attacked by opponent (canonical)
  pinned      uint64       (8B)  bitboard of own pieces pinned to own king (canonical)
  meta        uint8[4]     (4B)  [castling_mask, ep_sq_or_255, rule50, flags]
                                 flags: bits 0-1=rep(0..2), bit 2=in_check, bits 3-4=source_type
  move1       uint16       (2B)  primary target move (0..1857)
  move2       uint16       (2B)  Multi-PV #2 move (or 65535 masked)
  move3       uint16       (2B)  Multi-PV #3 move (or 65535 masked)
  reply_move  uint16       (2B)  opponent reply move in opponent canonical frame (or 65535)
  p1,p2,p3    uint8 x 3    (3B)  Multi-PV soft policy weights summing to 255
  moves_left  uint8        (1B)  plies remaining (255 = masked)
  wdl         uint8[3]     (3B)  [W, D, L] quantized summing to 255
  eval_depth  uint8        (1B)  Stockfish search depth (0 if unavailable)
  cp_i16      int16        (2B)  side-to-move centipawns clamped [-10000, 10000] (32767 = masked)
  puzzle_elo  uint16       (2B)  Lichess puzzle rating (0 = non-puzzle)
Total = 32 + 8 + 8 + 8 + 4 + 8 + 4 + 4 + 4 = 80 bytes.
"""

from __future__ import annotations

import hashlib
import math

import chess
import numpy as np
import torch

from .moves import mirror_square

INPUT_CHANNELS = 24
MASKED_MOVE = 65535
MASKED_MLH = 255
MASKED_CP = 32767

SOURCE_GAME = 0
SOURCE_EVAL = 1
SOURCE_PUZZLE = 2

SAMPLE_V2_DTYPE = np.dtype(
    [
        ("pieces", np.uint8, (32,)),
        ("own_atk", np.uint64),
        ("opp_atk", np.uint64),
        ("pinned", np.uint64),
        ("meta", np.uint8, (4,)),
        ("move1", np.uint16),
        ("move2", np.uint16),
        ("move3", np.uint16),
        ("reply_move", np.uint16),
        ("p1", np.uint8),
        ("p2", np.uint8),
        ("p3", np.uint8),
        ("moves_left", np.uint8),
        ("wdl", np.uint8, (3,)),
        ("eval_depth", np.uint8),
        ("cp_i16", np.int16),
        ("puzzle_elo", np.uint16),
    ],
    align=False,
)

assert SAMPLE_V2_DTYPE.itemsize == 80, f"Expected 80-byte dtype, got {SAMPLE_V2_DTYPE.itemsize}"

# Cached bit-position constants for fast GPU unpacking
_BIT_SHIFTS_64_CACHE: dict[torch.device, torch.Tensor] = {}
_SQ_INDICES_64_CACHE: dict[torch.device, torch.Tensor] = {}
_PIECE_VALS_12_CACHE: dict[torch.device, torch.Tensor] = {}
_CASTLE_BITS_4_CACHE: dict[torch.device, torch.Tensor] = {}


def _mirror_bitboard(bb: int) -> int:
    """Flip a 64-bit chess bitboard vertically (rank 1 <-> rank 8)."""
    out = 0
    for r in range(8):
        byte = (bb >> (r * 8)) & 0xFF
        out |= byte << ((7 - r) * 8)
    return out


def compute_tactical_bitboards(board: chess.Board) -> tuple[int, int, int, bool]:
    """Compute canonical-orientation (own_atk, opp_atk, pinned, in_check) bitboards."""
    stm = board.turn
    opp = not stm

    own_atk = 0
    for sq in chess.SquareSet(board.occupied_co[stm]):
        own_atk |= int(board.attacks_mask(sq))

    opp_atk = 0
    for sq in chess.SquareSet(board.occupied_co[opp]):
        opp_atk |= int(board.attacks_mask(sq))

    pinned = 0
    for sq in chess.SquareSet(board.occupied_co[stm]):
        if board.is_pinned(stm, sq):
            pinned |= 1 << sq

    in_check = bool(board.is_check())
    if stm == chess.BLACK:
        own_atk = _mirror_bitboard(own_atk)
        opp_atk = _mirror_bitboard(opp_atk)
        pinned = _mirror_bitboard(pinned)

    return own_atk, opp_atk, pinned, in_check


def _pack_board_pieces(board: chess.Board) -> np.ndarray:
    """Pack 64 squares into 32 bytes (4-bit nibble per square) in canonical STM frame."""
    turn = board.turn
    nibbles = np.zeros(64, dtype=np.uint8)
    for sq, piece in board.piece_map().items():
        csq = mirror_square(sq) if turn == chess.BLACK else sq
        offset = 0 if piece.color == turn else 6
        nibbles[csq] = offset + piece.piece_type  # 1..6 own, 7..12 opp
    return (nibbles[0::2] | (nibbles[1::2] << 4)).astype(np.uint8)


def _castling_mask(board: chess.Board) -> int:
    turn = board.turn
    opp = not turn
    mask = 0
    if board.has_kingside_castling_rights(turn):
        mask |= 1
    if board.has_queenside_castling_rights(turn):
        mask |= 2
    if board.has_kingside_castling_rights(opp):
        mask |= 4
    if board.has_queenside_castling_rights(opp):
        mask |= 8
    return mask


def _quantize_wdl_u8(wdl: tuple[float, float, float]) -> tuple[int, int, int]:
    w, d, l = float(wdl[0]), float(wdl[1]), float(wdl[2])
    s = max(1e-9, w + d + l)
    vals = [w / s * 255.0, d / s * 255.0, l / s * 255.0]
    ints = [int(math.floor(v)) for v in vals]
    rem = 255 - sum(ints)
    order = sorted(range(3), key=lambda i: vals[i] - ints[i], reverse=True)
    for k in range(rem):
        ints[order[k]] += 1
    return (ints[0], ints[1], ints[2])


def canonical_fen_hash(board: chess.Board) -> int:
    """Deterministic 64-bit hash of board position (no move clocks) for zero-leakage splits."""
    key = " ".join(board.fen().split()[:4]).encode("ascii")
    digest = hashlib.blake2b(key, digest_size=8).digest()
    return int.from_bytes(digest, "little")


def pack_sample_v2(
    board: chess.Board,
    *,
    move1: int,
    wdl: tuple[float, float, float],
    move2: int = MASKED_MOVE,
    move3: int = MASKED_MOVE,
    reply_move: int = MASKED_MOVE,
    p1: int = 255,
    p2: int = 0,
    p3: int = 0,
    moves_left: int = MASKED_MLH,
    eval_depth: int = 0,
    cp_stm: float | None = None,
    puzzle_elo: int = 0,
    repetition: int = 0,
    source_type: int = SOURCE_EVAL,
) -> np.ndarray:
    """Pack a chess position and v2 multi-task targets into a 1-element 80-byte record."""
    rec = np.zeros(1, dtype=SAMPLE_V2_DTYPE)
    own_atk, opp_atk, pinned, in_check = compute_tactical_bitboards(board)

    ep_sq = board.ep_square
    if ep_sq is None:
        ep_byte = 255
    else:
        ep_byte = mirror_square(ep_sq) if board.turn == chess.BLACK else ep_sq

    rule50 = max(0, min(255, int(board.halfmove_clock)))
    rep_clamped = max(0, min(2, int(repetition)))
    src_clamped = max(0, min(3, int(source_type)))
    flags = rep_clamped | (4 if in_check else 0) | (src_clamped << 3)

    rec["pieces"][0] = _pack_board_pieces(board)
    rec["own_atk"][0] = np.uint64(own_atk)
    rec["opp_atk"][0] = np.uint64(opp_atk)
    rec["pinned"][0] = np.uint64(pinned)
    rec["meta"][0] = np.array([_castling_mask(board), ep_byte, rule50, flags], dtype=np.uint8)
    rec["move1"][0] = np.uint16(move1)
    rec["move2"][0] = np.uint16(move2)
    rec["move3"][0] = np.uint16(move3)
    rec["reply_move"][0] = np.uint16(reply_move)
    rec["p1"][0] = np.uint8(p1)
    rec["p2"][0] = np.uint8(p2)
    rec["p3"][0] = np.uint8(p3)
    rec["moves_left"][0] = np.uint8(max(0, min(255, int(moves_left))))
    rec["wdl"][0] = np.array(_quantize_wdl_u8(wdl), dtype=np.uint8)
    rec["eval_depth"][0] = np.uint8(max(0, min(255, int(eval_depth))))
    if cp_stm is None:
        rec["cp_i16"][0] = np.int16(MASKED_CP)
    else:
        rec["cp_i16"][0] = np.int16(max(-10000, min(10000, int(round(cp_stm)))))
    rec["puzzle_elo"][0] = np.uint16(max(0, min(65535, int(puzzle_elo))))
    return rec


def board_to_tensor_24ch(board: chess.Board, repetition: int = 0) -> np.ndarray:
    """CPU reference encoder returning float32 tensor of shape (24, 8, 8)."""
    x = np.zeros((INPUT_CHANNELS, 64), dtype=np.float32)
    turn = board.turn

    # 0..11: piece planes
    for sq, piece in board.piece_map().items():
        csq = mirror_square(sq) if turn == chess.BLACK else sq
        offset = 0 if piece.color == turn else 6
        ch = offset + (piece.piece_type - 1)
        x[ch, csq] = 1.0

    # 12..15: castling rights
    cm = _castling_mask(board)
    for bit in range(4):
        if (cm >> bit) & 1:
            x[12 + bit, :] = 1.0

    # 16: en passant target square
    if board.ep_square is not None:
        ep_csq = mirror_square(board.ep_square) if turn == chess.BLACK else board.ep_square
        x[16, ep_csq] = 1.0

    # 17: rule50 / 100.0
    x[17, :] = min(255, max(0, int(board.halfmove_clock))) / 100.0

    # 18: repetition flag
    rep_clamped = max(0, min(2, int(repetition)))
    x[18, :] = rep_clamped / 2.0

    # 19: constant ones
    x[19, :] = 1.0

    # 20..23: tactical planes (in_check, own_attacks, opp_attacks, pinned_pieces)
    own_atk, opp_atk, pinned, in_check = compute_tactical_bitboards(board)
    if in_check:
        x[20, :] = 1.0
    for sq in range(64):
        mask = 1 << sq
        if own_atk & mask:
            x[21, sq] = 1.0
        if opp_atk & mask:
            x[22, sq] = 1.0
        if pinned & mask:
            x[23, sq] = 1.0

    return x.reshape(INPUT_CHANNELS, 8, 8)


def _get_device_consts(device: torch.device):
    if device not in _BIT_SHIFTS_64_CACHE:
        _BIT_SHIFTS_64_CACHE[device] = torch.arange(64, dtype=torch.int64, device=device).view(1, 64)
        _SQ_INDICES_64_CACHE[device] = torch.arange(64, dtype=torch.int64, device=device).view(1, 64)
        _PIECE_VALS_12_CACHE[device] = torch.arange(1, 13, dtype=torch.uint8, device=device).view(1, 12, 1)
        _CASTLE_BITS_4_CACHE[device] = (1 << torch.arange(4, dtype=torch.uint8, device=device)).view(1, 4, 1)
    return (
        _BIT_SHIFTS_64_CACHE[device],
        _SQ_INDICES_64_CACHE[device],
        _PIECE_VALS_12_CACHE[device],
        _CASTLE_BITS_4_CACHE[device],
    )


def unpack_batch_v2_to_tensor_gpu(
    batch: np.ndarray,
    device: torch.device | str,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Vectorized GPU bitwise unpack of an 80-byte batch -> (B, 24, 8, 8) exact tensor."""
    dev = torch.device(device)
    bsz = int(batch.shape[0])
    bit_shifts, sq_idx, piece_vals, castle_bits = _get_device_consts(dev)

    # Copy raw contiguous bytes once (pin/H2D fast path)
    raw_u8 = np.ascontiguousarray(batch.view(np.uint8)).reshape(bsz, 80)
    raw = torch.from_numpy(raw_u8).to(dev, non_blocking=True)

    pieces_b = raw[:, 0:32]
    # Reconstruct uint64 bitboards via little-endian byte shifts (safe across signed int64 in PyTorch)
    byte_shifts = (torch.arange(8, dtype=torch.int64, device=dev) * 8).view(1, 8)

    def _decode_bb(slice_b: torch.Tensor) -> torch.Tensor:
        val = (slice_b.to(torch.int64) << byte_shifts).sum(dim=1, keepdim=True)
        return ((val >> bit_shifts) & 1).to(dtype)

    own_atk_plane = _decode_bb(raw[:, 32:40])
    opp_atk_plane = _decode_bb(raw[:, 40:48])
    pinned_plane = _decode_bb(raw[:, 48:56])

    meta = raw[:, 56:60]
    castle_b = meta[:, 0]
    ep_b = meta[:, 1]
    rule50_b = meta[:, 2]
    flags_b = meta[:, 3]

    out = torch.zeros((bsz, INPUT_CHANNELS, 64), dtype=dtype, device=dev)

    # 0..11: piece nibbles
    nibbles = torch.empty((bsz, 64), dtype=torch.uint8, device=dev)
    nibbles[:, 0::2] = pieces_b & 0x0F
    nibbles[:, 1::2] = (pieces_b >> 4) & 0x0F
    out[:, 0:12, :] = (nibbles.unsqueeze(1) == piece_vals).to(dtype)

    # 12..15: castling rights
    out[:, 12:16, :] = ((castle_b.view(bsz, 1, 1) & castle_bits) != 0).to(dtype)

    # 16: en passant target square
    out[:, 16, :] = (ep_b.to(torch.int64).unsqueeze(1) == sq_idx).to(dtype)

    # 17: rule50 / 100.0
    out[:, 17, :] = (rule50_b.to(torch.float32) / 100.0).to(dtype).unsqueeze(1)

    # 18: repetition flag
    rep = (flags_b & 0x03).to(torch.float32) / 2.0
    out[:, 18, :] = rep.to(dtype).unsqueeze(1)

    # 19: constant ones
    out[:, 19, :] = 1.0

    # 20: in_check
    in_check = ((flags_b & 0x04) != 0).to(dtype).unsqueeze(1)
    out[:, 20, :] = in_check

    # 21..23: tactical attack & pin bitboards
    out[:, 21, :] = own_atk_plane
    out[:, 22, :] = opp_atk_plane
    out[:, 23, :] = pinned_plane

    return out.view(bsz, INPUT_CHANNELS, 8, 8)
