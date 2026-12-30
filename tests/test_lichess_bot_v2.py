"""Verification tests for Arl-2 Pro Lichess Bot v2."""

from __future__ import annotations

import random
import sys
from pathlib import Path

import chess
import chess.polyglot

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from lichess_bot_v2 import (  # noqa: E402
    compute_contempt,
    compute_time_budget_ms,
    load_token,
    probe_opening_book,
)
from arl_chess2.search.mcts_v2 import (  # noqa: E402
    Arl2GPUEvaluator,
    Arl2HybridMCTS,
    MCTS2Config,
)


def test_load_token() -> None:
    tok = load_token()
    assert isinstance(tok, str) and len(tok) >= 10
    print("[PASS] test_load_token (resolved, length ok)")


def test_opening_book_probe() -> None:
    book_path = ROOT / "tools" / "books" / "opening.bin"
    assert book_path.exists(), f"Missing book: {book_path}"
    with chess.polyglot.open_reader(str(book_path)) as reader:
        b = chess.Board()
        mv = probe_opening_book(reader, b, max_ply=16, rng=random.Random(42))
        assert mv is not None and mv in b.legal_moves
        # Should return None when ply >= max_ply
        assert probe_opening_book(reader, b, max_ply=0) is None
        print(f"[PASS] test_opening_book_probe (startpos -> {b.san(mv)})")


def test_time_budget_math() -> None:
    # Bullet 1+1
    b_bul, h_bul, s_bul = compute_time_budget_ms(60_000, 1_000, ply=10)
    assert 150.0 <= b_bul <= h_bul < 60_000.0 and s_bul == 12000

    # Blitz 3+2
    b_blz, h_blz, s_blz = compute_time_budget_ms(180_000, 2_000, ply=20)
    assert 150.0 <= b_blz <= h_blz < 180_000.0 and s_blz == 12000

    # Low clock 2s + 0
    b_low, h_low, s_low = compute_time_budget_ms(2_000, 0, ply=60)
    assert 0.0 < b_low <= h_low < 2_000.0 and s_low == 128

    print(
        f"[PASS] test_time_budget_math "
        f"(bullet={b_bul:.0f}/{h_bul:.0f}ms, blitz={b_blz:.0f}/{h_blz:.0f}ms, low={b_low:.0f}/{h_low:.0f}ms)"
    )


def test_contempt() -> None:
    assert compute_contempt(None) == 0.03
    assert compute_contempt(2200) == 0.08
    assert compute_contempt(2700) == 0.02
    assert compute_contempt(3100) == -0.03
    print("[PASS] test_contempt")


def test_live_gpu_search() -> None:
    ckpt = ROOT / "checkpoints" / "arl2_pro_v21_anneal" / "best.pt"
    assert ckpt.exists(), f"Missing checkpoint: {ckpt}"
    syz = ROOT / "tools" / "syzygy"
    ev = Arl2GPUEvaluator(
        ckpt,
        use_bf16=True,
        use_cuda_graph=True,
        graph_batch_size=32,
        root_loops=4,
        leaf_loops=2,
    )
    mcts = Arl2HybridMCTS(
        ev,
        MCTS2Config(
            simulations=12000,
            batch_size=32,
            policy_temp=1.35,
            uncertainty_beta=2.0,
            mlh_weight=0.015,
            reuse_tree=True,
            smart_pruning=True,
            mate_solver_nodes=4000,
            syzygy_path=str(syz) if syz.exists() else None,
        ),
    )
    try:
        b = chess.Board()
        mcts.search(b, simulations=64, time_budget_ms=0.0, max_time_ms=0.0)
        mcts.clear_tree()
        res = mcts.search(b, simulations=12000, temperature=0.0, time_budget_ms=250.0, max_time_ms=450.0)
        assert res.best_move is not None and res.best_move in b.legal_moves
        assert res.simulations >= 32
        print(
            f"[PASS] test_live_gpu_search "
            f"(move={res.best_move_san}, sims={res.simulations}, nps={int(res.nps)}, ms={res.elapsed_ms:.1f})"
        )
    finally:
        mcts.close()


if __name__ == "__main__":
    test_load_token()
    test_opening_book_probe()
    test_time_budget_math()
    test_contempt()
    test_live_gpu_search()
    print("ALL TESTS PASSED!")
