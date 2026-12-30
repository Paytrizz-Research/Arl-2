"""High-throughput streaming parser for `Lichess/chess-position-evaluations` Parquet shards.

Uses lazy `pyarrow` import inside file readers so core parsing logic stays testable
even in environments without pyarrow installed. Applies smart sampling boosts:
  - Strict `depth >= min_depth` (default 25)
  - 100% keep on playable endgames (`<= 10` pieces, `|cp| <= 1500`)
  - 100% keep on only-move / sharp-gap positions (`|PV1 - PV2| >= 120 cp`)
  - Downsample decided positions (`dead_pos_keep`) and ultra-flat middlegames (`flat_keep`)
"""

from __future__ import annotations

import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import chess
import numpy as np

from ..encoding.board import MASKED_MOVE, SOURCE_EVAL, canonical_fen_hash, pack_sample_v2
from ..encoding.moves import encode_move
from ..encoding.wdl import compute_board_material, compute_multipv_probs, eval_to_wdl

ParquetRow = tuple[str, int, int, int | None, int | None]
GroupedFen = tuple[str, list[ParquetRow]]


def _pv_score_stm_white_ref(
    cp_w: int | None,
    mate_w: int | None,
    turn: chess.Color,
) -> tuple[float | None, int | None, float]:
    """Convert White-perspective Lichess Parquet (cp, mate) to side-to-move frame."""
    sign = 1.0 if turn == chess.WHITE else -1.0
    if mate_w is not None:
        mate_stm = int(mate_w) if turn == chess.WHITE else -int(mate_w)
        eff_cp = (10000.0 - min(50, abs(mate_stm)) * 100.0) * (1.0 if mate_stm > 0 else -1.0)
        return None, mate_stm, eff_cp
    if cp_w is not None:
        cp_stm = float(cp_w) * sign
        return cp_stm, None, max(-10000.0, min(10000.0, cp_stm))
    return None, None, 0.0


def group_parquet_table_rows(
    fens: list[str],
    lines: list[str],
    depths: list[int],
    knodes: list[int],
    cps: list[int | None],
    mates: list[int | None],
    *,
    min_depth: int = 25,
) -> list[GroupedFen]:
    """Filter rows by `min_depth` and group evaluations by `fen`."""
    grouped: dict[str, list[ParquetRow]] = defaultdict(list)
    for fen, line, depth, kn, cp_w, mate_w in zip(fens, lines, depths, knodes, cps, mates):
        if not fen or not line:
            continue
        d = int(depth) if depth is not None else 0
        if d < min_depth:
            continue
        k = int(kn) if kn is not None else 0
        cp_val = int(cp_w) if cp_w is not None else None
        mate_val = int(mate_w) if mate_w is not None else None
        grouped[fen].append((line, d, k, cp_val, mate_val))
    return list(grouped.items())


def parse_grouped_parquet_fens(
    groups: list[GroupedFen],
    *,
    min_depth: int = 25,
    multipv_tau: float = 80.0,
    dead_pos_keep: float = 0.15,
    endgame_pieces: int = 10,
    only_move_gap_cp: float = 120.0,
    flat_keep: float = 0.75,
    seed: int = 42,
) -> list[tuple[int, bytes]]:
    """Parse grouped FEN evaluations into pickle-friendly `(fen_hash, record_80b)` pairs."""
    rng = random.Random(seed)
    results: list[tuple[int, bytes]] = []

    for fen, rows in groups:
        if not rows:
            continue
        # Keep only rows from the highest-(depth, knodes) evaluation block
        best_key = (-1, -1)
        for _, d, k, _, _ in rows:
            if d < min_depth:
                continue
            key = (d, k)
            if key > best_key:
                best_key = key
        if best_key[0] < min_depth:
            continue

        top_rows = [r for r in rows if (r[1], r[2]) == best_key]
        if not top_rows:
            continue

        try:
            board = chess.Board(fen)
        except ValueError:
            continue
        if board.is_game_over():
            continue

        turn = board.turn
        depth = best_key[0]
        parsed_moves: list[int] = []
        parsed_eff_cps: list[float] = []
        seen_moves: set[int] = set()
        primary_cp_stm: float | None = None
        primary_mate_stm: int | None = None
        reply_idx = MASKED_MOVE

        # Order PVs by best score for side-to-move first
        scored_rows: list[tuple[float, float | None, int | None, list[str]]] = []
        for line, _, _, cp_w, mate_w in top_rows:
            tokens = line.strip().split()
            if not tokens:
                continue
            cp_stm, mate_stm, eff_cp = _pv_score_stm_white_ref(cp_w, mate_w, turn)
            scored_rows.append((eff_cp, cp_stm, mate_stm, tokens))
        scored_rows.sort(key=lambda x: x[0], reverse=True)

        for eff_cp, cp_stm, mate_stm, tokens in scored_rows:
            if len(parsed_moves) >= 3:
                break
            try:
                mv = chess.Move.from_uci(tokens[0])
            except ValueError:
                continue
            if mv not in board.legal_moves:
                continue
            m_idx = encode_move(mv, turn)
            if m_idx in seen_moves:
                continue
            seen_moves.add(m_idx)

            if len(parsed_moves) == 0:
                primary_cp_stm = cp_stm
                primary_mate_stm = mate_stm
                if len(tokens) >= 2:
                    tmp = board.copy(stack=False)
                    tmp.push(mv)
                    try:
                        rep_mv = chess.Move.from_uci(tokens[1])
                        if rep_mv in tmp.legal_moves:
                            reply_idx = encode_move(rep_mv, tmp.turn)
                    except ValueError:
                        reply_idx = MASKED_MOVE

            parsed_moves.append(m_idx)
            parsed_eff_cps.append(eff_cp)

        if not parsed_moves:
            continue

        # Smart sampling boosts: Endgame & Only-Move (sharp PV1-PV2 gap)
        n_pieces = len(board.piece_map())
        is_endgame = n_pieces <= endgame_pieces and (
            primary_mate_stm is None and primary_cp_stm is not None and abs(primary_cp_stm) <= 1500.0
        )
        is_only_move = (
            len(parsed_eff_cps) >= 2 and abs(parsed_eff_cps[0] - parsed_eff_cps[1]) >= only_move_gap_cp
        )
        is_dead = (primary_mate_stm is not None) or (
            primary_cp_stm is not None and abs(primary_cp_stm) > 1000.0
        )
        is_flat = (
            len(parsed_eff_cps) >= 2
            and primary_mate_stm is None
            and primary_cp_stm is not None
            and abs(primary_cp_stm) < 15.0
            and abs(parsed_eff_cps[0] - parsed_eff_cps[1]) < 15.0
        )

        if is_endgame or is_only_move:
            pass  # Always keep 100%
        elif is_dead and dead_pos_keep < 1.0:
            if rng.random() > dead_pos_keep:
                continue
        elif is_flat and flat_keep < 1.0:
            if rng.random() > flat_keep:
                continue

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
            moves_left=255,
            source_type=SOURCE_EVAL,
        )
        results.append((canonical_fen_hash(board), rec.tobytes()))
    return results


def iter_parquet_row_groups(
    parquet_path: str | Path,
    *,
    start_row_group: int = 0,
    min_depth: int = 25,
) -> Any:
    """Lazily read one Parquet file row-group by row-group using pyarrow C++ filtering."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(str(parquet_path))
    cols = ["fen", "line", "depth", "knodes", "cp", "mate"]
    for rg_idx in range(start_row_group, pf.num_row_groups):
        tbl = pf.read_row_group(rg_idx, columns=cols)
        if min_depth > 0:
            tbl = tbl.filter(pc.greater_equal(tbl["depth"], min_depth))
        if tbl.num_rows == 0:
            yield rg_idx, []
            continue
        groups = group_parquet_table_rows(
            tbl["fen"].to_pylist(),
            tbl["line"].to_pylist(),
            tbl["depth"].to_pylist(),
            tbl["knodes"].to_pylist(),
            tbl["cp"].to_pylist(),
            tbl["mate"].to_pylist(),
            min_depth=min_depth,
        )
        yield rg_idx, groups
