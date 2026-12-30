"""Regression tests for Syzygy DTZ zeroing-move and repetition handling."""

from __future__ import annotations

import sys
from pathlib import Path

import chess
import chess.syzygy

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from arl_chess2.search.mcts_v2 import Arl2HybridMCTS, MCTS2Config  # noqa: E402


def _make_syzygy_only_mcts() -> Arl2HybridMCTS:
    tb_dir = ROOT / "tools" / "syzygy"
    assert tb_dir.exists(), f"Missing Syzygy directory: {tb_dir}"
    mcts = Arl2HybridMCTS.__new__(Arl2HybridMCTS)
    mcts.evaluator = None  # type: ignore[assignment]
    mcts.cfg = MCTS2Config(syzygy_path=str(tb_dir))
    mcts._tb = chess.syzygy.open_tablebase(str(tb_dir))
    return mcts


def test_aw2euwvd_promotes_queen_immediately() -> None:
    mcts = _make_syzygy_only_mcts()
    try:
        board = chess.Board("6K1/2P5/8/8/4k3/8/8/8 w - - 1 89")
        hit = mcts._probe_syzygy(board)
        assert hit is not None
        mv, wdl = hit
        assert mv.uci() == "c7c8q", f"Expected c7c8q, got {mv.uci()}"
        assert wdl == 2
        res = mcts.search(board)
        assert res.syzygy_hit is True
        assert res.best_move is not None and res.best_move.uci() == "c7c8q"
        assert res.cp_white >= 1000
        print(f"[PASS] test_aw2euwvd_promotes_queen_immediately (mv={mv.uci()}, cp={res.cp_white:+d})")
    finally:
        mcts.close()


def test_kp_vs_k_converts_to_checkmate() -> None:
    mcts = _make_syzygy_only_mcts()
    try:
        board = chess.Board("6K1/2P5/8/8/4k3/8/8/8 w - - 1 89")
        for ply in range(40):
            if board.is_game_over():
                break
            hit = mcts._probe_syzygy(board)
            assert hit is not None
            mv, _ = hit
            board.push(mv)
            assert not board.is_repetition(2), f"Unexpected repetition at ply {ply + 1}: {board.fen()}"
        assert board.is_checkmate(), f"Expected checkmate, got {board.result()} fen={board.fen()}"
        assert board.turn == chess.BLACK
        print(f"[PASS] test_kp_vs_k_converts_to_checkmate (plies={len(board.move_stack)})")
    finally:
        mcts.close()


def test_kr_vs_k_converts_to_checkmate() -> None:
    mcts = _make_syzygy_only_mcts()
    try:
        board = chess.Board("8/8/8/4k3/8/8/R7/4K3 w - - 0 1")
        for ply in range(40):
            if board.is_game_over():
                break
            hit = mcts._probe_syzygy(board)
            assert hit is not None
            mv, _ = hit
            board.push(mv)
        assert board.is_checkmate(), f"Expected checkmate, got {board.result()} fen={board.fen()}"
        assert board.turn == chess.BLACK
        print(f"[PASS] test_kr_vs_k_converts_to_checkmate (plies={len(board.move_stack)})")
    finally:
        mcts.close()


def test_repetition_avoidance_when_winning() -> None:
    mcts = _make_syzygy_only_mcts()
    try:
        board = chess.Board("6K1/2P5/8/8/4k3/8/8/8 w - - 1 89")
        # Create prior position history matching g8h8 -> e4e5 -> h8g8 -> e5e4
        board.push_uci("g8h8")
        board.push_uci("e4e5")
        board.push_uci("h8g8")
        board.push_uci("e5e4")
        hit = mcts._probe_syzygy(board)
        assert hit is not None
        mv, wdl = hit
        assert mv.uci() != "g8h8", "Must not repeat g8h8 into draw when winning!"
        assert mv.uci() == "c7c8q"
        assert wdl == 2
        print(f"[PASS] test_repetition_avoidance_when_winning (chose {mv.uci()})")
    finally:
        mcts.close()


if __name__ == "__main__":
    test_aw2euwvd_promotes_queen_immediately()
    test_kp_vs_k_converts_to_checkmate()
    test_kr_vs_k_converts_to_checkmate()
    test_repetition_avoidance_when_winning()
    print("ALL SYZYGY ENDGAME TESTS PASSED!")
