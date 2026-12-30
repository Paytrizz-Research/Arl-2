"""High-purity PGN game streamer for Arl-2 into exact 80-byte binary records.

Filters strictly before python-chess parsing:
  - WhiteElo >= min_elo and BlackElo >= min_elo (Stage A: 2200, Stage B: 2400)
  - Termination == "Normal"
  - TimeControl base >= min_base_time_sec (default 180s)
  - Result in {"1-0", "0-1", "1/2-1/2"} and movetext contains "[%eval"

Position-level filters:
  - Anti-blunder filter: drops moves causing eval drop > max_blunder_cp (or losing forced mate)
  - Opening transposition cap: limits repeated positions at ply < 16 to max_opening_dups (5)
  - Downsamples ply < 6 (20%) and decided positions |cp| > 1000 or mate (15%)
  - Material-aware WDL blended 0.80 * WDL_SF + 0.20 * outcome, exact moves_left, reply_move
"""

from __future__ import annotations

import io
import random
import re
from pathlib import Path
from typing import Iterator

import chess
import chess.pgn
import numpy as np

from ..encoding.board import MASKED_MOVE, SOURCE_GAME, canonical_fen_hash, pack_sample_v2
from ..encoding.moves import encode_move
from ..encoding.wdl import blend_wdl, compute_board_material, eval_to_wdl, parse_eval_comment

_EVAL_TAG_RE = re.compile(r"\[%eval\s+([^\]]+)\]")
_VALID_RESULTS = {"1-0": 1, "0-1": -1, "1/2-1/2": 0}


def _parse_headers_fast(header_lines: list[str]) -> dict[str, str]:
    headers: dict[str, str] = {}
    for line in header_lines:
        if not line.startswith("["):
            continue
        sp = line.find(" ")
        q1 = line.find('"', sp)
        q2 = line.rfind('"')
        if sp > 1 and q1 > sp and q2 > q1:
            headers[line[1:sp]] = line[q1 + 1 : q2]
    return headers


def _parse_base_time_sec(tc: str) -> int:
    if not tc or tc == "-":
        return 0
    base_str = tc.split("+", 1)[0].strip()
    try:
        return int(base_str)
    except ValueError:
        return 0


def _passes_prefilter(headers: dict[str, str], movetext: str, min_elo: int, min_base_time_sec: int) -> bool:
    if headers.get("Result") not in _VALID_RESULTS:
        return False
    if headers.get("Termination") != "Normal":
        return False
    if "[%eval" not in movetext:
        return False
    try:
        w_elo = int(headers.get("WhiteElo", "0"))
        b_elo = int(headers.get("BlackElo", "0"))
    except ValueError:
        return False
    if w_elo < min_elo or b_elo < min_elo:
        return False
    if _parse_base_time_sec(headers.get("TimeControl", "")) < min_base_time_sec:
        return False
    return True


def _eval_drop_cp(
    cp_before: float | None,
    mate_before: int | None,
    cp_after_stm_opp: float | None,
    mate_after_stm_opp: int | None,
) -> float:
    """Estimate centipawn loss suffered by the mover (positive = worse for mover)."""
    # After mover's move, evaluation is from opponent perspective -> negate
    cp_after = -cp_after_stm_opp if cp_after_stm_opp is not None else None
    mate_after = -mate_after_stm_opp if mate_after_stm_opp is not None else None

    if mate_before is not None and mate_before > 0:
        if mate_after is not None and mate_after > 0:
            return 0.0
        return 5000.0
    if mate_after is not None and mate_after < 0 and (mate_before is None or mate_before > 0):
        return 5000.0
    if cp_before is not None and cp_after is not None:
        return max(0.0, cp_before - cp_after)
    return 0.0


def parse_pgn_game_v2(
    pgn_text: str,
    *,
    min_elo: int = 2200,
    min_base_time_sec: int = 180,
    max_blunder_cp: float = 100.0,
    opening_cap_counts: dict[int, int] | None = None,
    max_opening_dups: int = 5,
    early_ply_keep: float = 0.20,
    dead_pos_keep: float = 0.15,
    sf_wdl_weight: float = 0.80,
    rng: random.Random | None = None,
) -> list[np.ndarray]:
    """Parse one complete PGN game string into a list of 80-byte Arl-2 records."""
    game = chess.pgn.read_game(io.StringIO(pgn_text))
    if game is None:
        return []
    result_white = _VALID_RESULTS.get(game.headers.get("Result", ""))
    if result_white is None:
        return []
    if game.headers.get("Termination") != "Normal":
        return []
    try:
        if int(game.headers.get("WhiteElo", "0")) < min_elo or int(game.headers.get("BlackElo", "0")) < min_elo:
            return []
    except ValueError:
        return []
    if _parse_base_time_sec(game.headers.get("TimeControl", "")) < min_base_time_sec:
        return []

    nodes = list(game.mainline())
    total_plies = len(nodes)
    if total_plies < 10:
        return []

    # Collect per-ply (board_before, move, cp_white_before, mate_white_before, rep)
    board = game.board()
    rep_counts: dict[int, int] = {canonical_fen_hash(board): 1}
    eval_list: list[tuple[float | None, int | None]] = []
    boards_before: list[chess.Board] = []
    moves: list[chess.Move] = []
    reps: list[int] = []

    for node in nodes:
        boards_before.append(board.copy(stack=False))
        mv = node.move
        moves.append(mv)
        h_cur = canonical_fen_hash(board)
        reps.append(max(0, rep_counts.get(h_cur, 1) - 1))

        m = _EVAL_TAG_RE.search(node.comment or "")
        if m:
            eval_list.append(parse_eval_comment(m.group(1)))
        else:
            eval_list.append((None, None))

        board.push(mv)
        h_next = canonical_fen_hash(board)
        rep_counts[h_next] = rep_counts.get(h_next, 0) + 1

    # Require eval coverage on at least half the game
    if sum(1 for c, mt in eval_list if c is not None or mt is not None) < max(6, total_plies // 2):
        return []

    records: list[np.ndarray] = []
    r_gen = rng or random.Random(42)

    for ply in range(total_plies):
        snap = boards_before[ply]
        mv = moves[ply]
        sign = 1.0 if snap.turn == chess.WHITE else -1.0

        # Eval before move (previous node's eval comment, or startpos baseline +20 cp)
        if ply == 0:
            cp_w_before, mate_w_before = 20.0, None
        else:
            cp_w_before, mate_w_before = eval_list[ply - 1]
        cp_w_after, mate_w_after = eval_list[ply]
        if cp_w_before is None and mate_w_before is None:
            continue
        if cp_w_after is None and mate_w_after is None:
            continue

        cp_stm_before = cp_w_before * sign if cp_w_before is not None else None
        mate_stm_before = int(mate_w_before * sign) if mate_w_before is not None else None
        # Opposite side after move
        cp_opp_after = cp_w_after * (-sign) if cp_w_after is not None else None
        mate_opp_after = int(mate_w_after * (-sign)) if mate_w_after is not None else None

        drop = _eval_drop_cp(cp_stm_before, mate_stm_before, cp_opp_after, mate_opp_after)
        if drop > max_blunder_cp:
            continue

        # Opening transposition cap
        if opening_cap_counts is not None and ply < 16:
            h_pos = canonical_fen_hash(snap)
            cnt = opening_cap_counts.get(h_pos, 0)
            if cnt >= max_opening_dups:
                continue
            opening_cap_counts[h_pos] = cnt + 1

        if ply < 6 and early_ply_keep < 1.0 and r_gen.random() > early_ply_keep:
            continue

        is_dead = (mate_stm_before is not None) or (cp_stm_before is not None and abs(cp_stm_before) > 1000.0)
        if is_dead and dead_pos_keep < 1.0 and r_gen.random() > dead_pos_keep:
            continue

        m_idx = encode_move(mv, snap.turn)
        reply_idx = MASKED_MOVE
        if ply + 1 < total_plies:
            rep_mv = moves[ply + 1]
            rep_board = boards_before[ply + 1]
            if rep_mv in rep_board.legal_moves:
                reply_idx = encode_move(rep_mv, rep_board.turn)

        mat = compute_board_material(snap)
        sf_wdl = eval_to_wdl(cp_stm_before, mate_stm_before, material=mat)
        outcome_stm = result_white if snap.turn == chess.WHITE else -result_white
        blended = blend_wdl(sf_wdl, outcome_stm, sf_weight=sf_wdl_weight)

        cp_store = cp_stm_before
        if cp_store is None and mate_stm_before is not None:
            cp_store = 9000.0 if mate_stm_before > 0 else -9000.0

        rec = pack_sample_v2(
            snap,
            move1=m_idx,
            wdl=blended,
            reply_move=reply_idx,
            p1=255,
            p2=0,
            p3=0,
            moves_left=min(254, total_plies - ply),
            eval_depth=0,
            cp_stm=cp_store,
            puzzle_elo=0,
            repetition=reps[ply],
            source_type=SOURCE_GAME,
        )
        records.append(rec)

    return records


def iter_games_v2_zst(
    text_stream: io.TextIOBase,
    *,
    min_elo: int = 2200,
    min_base_time_sec: int = 180,
    max_blunder_cp: float = 100.0,
    max_opening_dups: int = 5,
    early_ply_keep: float = 0.20,
    dead_pos_keep: float = 0.15,
    sf_wdl_weight: float = 0.80,
    seed: int = 42,
) -> Iterator[tuple[int, list[np.ndarray]]]:
    """Yield (game_index, [80B records...]) from a decompressed PGN text stream."""
    rng = random.Random(seed)
    opening_caps: dict[int, int] = {}
    header_lines: list[str] = []
    body_lines: list[str] = []
    in_body = False
    game_idx = 0

    def _flush_game():
        nonlocal game_idx
        if not header_lines or not body_lines:
            return None
        headers = _parse_headers_fast(header_lines)
        movetext = " ".join(body_lines)
        if not _passes_prefilter(headers, movetext, min_elo, min_base_time_sec):
            return None
        full_pgn = "\n".join(header_lines) + "\n\n" + movetext
        recs = parse_pgn_game_v2(
            full_pgn,
            min_elo=min_elo,
            min_base_time_sec=min_base_time_sec,
            max_blunder_cp=max_blunder_cp,
            opening_cap_counts=opening_caps,
            max_opening_dups=max_opening_dups,
            early_ply_keep=early_ply_keep,
            dead_pos_keep=dead_pos_keep,
            sf_wdl_weight=sf_wdl_weight,
            rng=rng,
        )
        if not recs:
            return None
        idx = game_idx
        game_idx += 1
        return idx, recs

    for raw in text_stream:
        line = raw.strip()
        if not line:
            if in_body:
                out = _flush_game()
                header_lines.clear()
                body_lines.clear()
                in_body = False
                if out is not None:
                    yield out
            continue
        if line.startswith("[") and not in_body:
            header_lines.append(line)
        else:
            in_body = True
            body_lines.append(line)

    if header_lines and body_lines:
        out = _flush_game()
        if out is not None:
            yield out
