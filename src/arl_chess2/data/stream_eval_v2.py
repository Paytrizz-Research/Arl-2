"""Streaming parser for Lichess Stockfish Eval DB (.jsonl.zst) into 80-byte Arl-2 records.

Extracts:
  - Highest-(depth, knodes) evaluation block meeting `min_depth`
  - Up to 3 Multi-PV moves (PV1, PV2, PV3) with cp-gap softmax weights summing to 255
  - Opponent reply move (`reply_move = PV1[1]` encoded in opponent canonical frame)
  - Side-to-move centipawn score (`cp_i16`), search depth (`eval_depth`), and material-aware WDL
  - Dead-position downsampling (`|cp| > 1000` or forced mate) for sharper training focus
"""

from __future__ import annotations

import io
import json
import random
from pathlib import Path
from typing import Any, Iterator

import chess
import numpy as np

from ..encoding.board import MASKED_MOVE, SOURCE_EVAL, pack_sample_v2
from ..encoding.moves import encode_move
from ..encoding.wdl import compute_board_material, compute_multipv_probs, eval_to_wdl


def _pv_score_stm(pv: dict[str, Any], turn: chess.Color) -> tuple[float | None, int | None, float]:
    """Return (cp_stm, mate_stm, effective_cp_for_softmax) from a Lichess PV entry."""
    sign = 1.0 if turn == chess.WHITE else -1.0
    if "mate" in pv and pv["mate"] is not None:
        mate_w = int(pv["mate"])
        mate_stm = mate_w if turn == chess.WHITE else -mate_w
        eff_cp = (10000.0 - min(50, abs(mate_stm)) * 100.0) * (1.0 if mate_stm > 0 else -1.0)
        return None, mate_stm, eff_cp
    if "cp" in pv and pv["cp"] is not None:
        cp_stm = float(pv["cp"]) * sign
        return cp_stm, None, max(-10000.0, min(10000.0, cp_stm))
    return None, None, 0.0


def parse_eval_db_record_v2(
    obj: dict[str, Any],
    *,
    min_depth: int = 22,
    multipv_tau: float = 80.0,
    dead_pos_keep: float = 0.15,
    rng: random.Random | None = None,
) -> tuple[chess.Board, np.ndarray] | None:
    """Parse one Lichess Eval DB JSON object into (board, 80-byte record) or None."""
    fen = obj.get("fen")
    evals = obj.get("evals")
    if not fen or not isinstance(evals, list) or not evals:
        return None

    # Select highest (depth, knodes) block meeting min_depth
    best_ev = None
    best_key = (-1, -1)
    for ev in evals:
        d = int(ev.get("depth") or 0)
        if d < min_depth:
            continue
        pvs = ev.get("pvs")
        if not isinstance(pvs, list) or not pvs:
            continue
        kn = int(ev.get("knodes") or 0)
        key = (d, kn)
        if key > best_key:
            best_key = key
            best_ev = ev

    if best_ev is None:
        return None

    try:
        board = chess.Board(fen)
    except ValueError:
        return None
    if board.is_game_over():
        return None

    depth = best_key[0]
    turn = board.turn
    pvs = best_ev["pvs"]

    # Validate up to 3 distinct legal PV moves
    parsed_moves: list[int] = []
    parsed_eff_cps: list[float] = []
    seen_moves: set[int] = set()
    primary_cp_stm: float | None = None
    primary_mate_stm: int | None = None
    reply_idx = MASKED_MOVE

    for pv in pvs:
        if len(parsed_moves) >= 3:
            break
        line = str(pv.get("line") or "").strip().split()
        if not line:
            continue
        try:
            mv = chess.Move.from_uci(line[0])
        except ValueError:
            continue
        if mv not in board.legal_moves:
            continue
        m_idx = encode_move(mv, turn)
        if m_idx in seen_moves:
            continue
        seen_moves.add(m_idx)

        cp_stm, mate_stm, eff_cp = _pv_score_stm(pv, turn)
        if len(parsed_moves) == 0:
            primary_cp_stm = cp_stm
            primary_mate_stm = mate_stm
            # Extract forced/expected opponent reply from PV1[1]
            if len(line) >= 2:
                tmp = board.copy(stack=False)
                tmp.push(mv)
                try:
                    rep_mv = chess.Move.from_uci(line[1])
                    if rep_mv in tmp.legal_moves:
                        reply_idx = encode_move(rep_mv, tmp.turn)
                except ValueError:
                    reply_idx = MASKED_MOVE

        parsed_moves.append(m_idx)
        parsed_eff_cps.append(eff_cp)

    if not parsed_moves:
        return None

    # Downsample already-decided positions (keep dataset sharply focused on rich decisions)
    is_dead = (primary_mate_stm is not None) or (primary_cp_stm is not None and abs(primary_cp_stm) > 1000.0)
    if is_dead and dead_pos_keep < 1.0:
        r = rng.random() if rng is not None else random.random()
        if r > dead_pos_keep:
            return None

    p1, p2, p3 = compute_multipv_probs(parsed_eff_cps, tau=multipv_tau)
    move1 = parsed_moves[0]
    move2 = parsed_moves[1] if len(parsed_moves) >= 2 else MASKED_MOVE
    move3 = parsed_moves[2] if len(parsed_moves) >= 3 else MASKED_MOVE

    mat = compute_board_material(board)
    wdl = eval_to_wdl(primary_cp_stm, primary_mate_stm, material=mat)
    cp_store = primary_cp_stm
    if cp_store is None and primary_mate_stm is not None:
        cp_store = 9000.0 if primary_mate_stm > 0 else -9000.0

    rec = pack_sample_v2(
        board,
        move1=move1,
        move2=move2,
        move3=move3,
        reply_move=reply_idx,
        p1=p1,
        p2=p2,
        p3=p3,
        wdl=wdl,
        eval_depth=depth,
        cp_stm=cp_store,
        puzzle_elo=0,
        repetition=0,
        source_type=SOURCE_EVAL,
    )
    return board, rec


def iter_eval_db_v2_zst(
    source_path: str | Path,
    *,
    min_depth: int = 22,
    multipv_tau: float = 80.0,
    dead_pos_keep: float = 0.15,
    seed: int = 42,
) -> Iterator[tuple[chess.Board, np.ndarray]]:
    """Stream local .jsonl.zst file directly without extracting raw JSONL to disk."""
    import zstandard as zstd

    rng = random.Random(seed)
    dctx = zstd.ZstdDecompressor()
    with Path(source_path).open("rb") as fh:
        with dctx.stream_reader(fh) as reader:
            text_stream = io.TextIOWrapper(reader, encoding="utf-8", errors="replace")
            for line in text_stream:
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                parsed = parse_eval_db_record_v2(
                    obj,
                    min_depth=min_depth,
                    multipv_tau=multipv_tau,
                    dead_pos_keep=dead_pos_keep,
                    rng=rng,
                )
                if parsed is not None:
                    yield parsed
