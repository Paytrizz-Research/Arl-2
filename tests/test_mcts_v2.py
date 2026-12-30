"""Comprehensive tests for native Rust Hybrid MCTS v2 (arl2_mcts_rs)."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import chess
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from arl_chess2.encoding.board import board_to_tensor_24ch  # noqa: E402
from arl_chess2.encoding.moves import encode_move  # noqa: E402
from arl_chess2.search import (  # noqa: E402
    RUST_MCTS_V2_AVAILABLE,
    Arl2GPUEvaluator,
    Arl2HybridMCTS,
    MCTS2Config,
    unpack_raw60_to_tensor_24ch_gpu,
)
from arl2_mcts_rs import pack_fen_raw60_debug, solve_mate_debug  # noqa: E402


def test_raw60_24ch_bit_exact_parity() -> None:
    fens = [
        # 1. Startpos
        ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 0),
        # 2. Black to move, castling, rep=1
        ("rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR b KQkq - 0 2", 1),
        # 3. Italian Game midgame, rep=2
        ("r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4", 2),
        # 4. White pinned knight + check edge
        ("rnb1k1nr/pppp1ppp/8/4p3/1b1P4/2N5/PPP1PPPP/R1BQKBNR w KQkq - 2 3", 0),
        # 5. Black in check
        ("rnbqkbnr/ppp2ppp/4p3/3pP3/1Q6/8/PPPP1PPP/RNB1KBNR b KQkq - 1 3", 0),
        # 6. Black to move + legal en passant f3
        ("rnbqkbnr/ppp2ppp/8/3p4/3PpP2/8/PPP1P1PP/RNBQKBNR b KQkq f3 0 2", 1),
        # 7. White to move + en passant d6
        ("rnbqkbnr/ppp1pppp/8/2Pp4/8/8/PP1PPPPP/RNBQKBNR w KQkq d6 0 2", 0),
        # 8. Rook pinning bishop against Black king
        ("4k3/8/4b3/8/4R3/8/4K3/8 b - - 0 1", 2),
        # 9. White knight pinned to king on e1 by rook on e8
        ("4r1k1/8/8/8/8/8/4N3/4K3 w - - 0 1", 0),
        # 10. Diagonal pin + double check
        ("rnb1kbnr/pppp1ppp/8/4p3/7q/5P2/PPPPP1PP/RNBQKBNR w KQkq - 1 2", 0),
        # 11. Underpromotion / rank-7 pawn position (Black to move)
        ("4k3/8/8/8/8/8/p7/1R2K3 b - - 0 1", 0),
        # 12. White double check position
        ("4k3/8/8/8/1b6/8/4N3/4K2r w - - 0 1", 0),
        # 13. Partial castling rights (K vs q)
        ("r3k2r/pppq1ppp/2npbn2/2b1p3/2B1P3/2NPBN2/PPPQ1PPP/R3K2R w Kq - 6 8", 1),
    ]
    raw_list = []
    ref_list = []
    for fen, rep in fens:
        b = chess.Board(fen)
        raw_vec, legals_rs = pack_fen_raw60_debug(fen, rep)
        raw_list.append(np.frombuffer(raw_vec, dtype=np.uint8).copy())
        ref_list.append(board_to_tensor_24ch(b, repetition=rep))

        # Also assert 1:1 canonical move encoding parity!
        py_map = {mv.uci(): encode_move(mv, b.turn) for mv in b.legal_moves}
        rs_map = {uci: int(idx) for uci, idx in legals_rs}
        assert py_map == rs_map, f"Move encoding mismatch on {fen}:\nPY={py_map}\nRS={rs_map}"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    got = unpack_raw60_to_tensor_24ch_gpu(np.stack(raw_list, axis=0), device).cpu().numpy()
    ref = np.stack(ref_list, axis=0)
    diff = float(np.max(np.abs(got - ref)))
    assert diff == 0.0, f"24ch parity mismatch! max_abs_diff={diff}"
    print(f"[PASS] raw60 -> 24ch & 1858-move bit-exact parity ({len(fens)} tactical boards, max_abs_diff={diff})")


def test_mate_solver() -> None:
    # Scholar's Mate-in-1 (Qxf7#)
    t0 = time.monotonic()
    res1 = solve_mate_debug("r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4")
    dt1 = (time.monotonic() - t0) * 1000.0
    assert res1 == ("h5f7", 1), f"Expected h5f7 mate-in-1, got {res1}"

    # Classic back-rank Mate-in-2: 1. Qe8+ Rxe8 2. Rxe8# (no mate-in-1 exists)
    t1 = time.monotonic()
    res2 = solve_mate_debug("1r4k1/5ppp/8/8/8/8/4QPPP/4R1K1 w - - 0 1")
    dt2 = (time.monotonic() - t1) * 1000.0
    assert res2 == ("e2e8", 3), f"Expected e2e8 mate-in-2 (ply 3), got {res2}"

    # Startpos has no forced mate-in-2
    res_none = solve_mate_debug("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
    assert res_none is None, f"Startpos should not have mate-in-2, got {res_none}"
    print(f"[PASS] Hybrid CPU Mate-Solver: M1={res1} ({dt1:.2f}ms), M2={res2} ({dt2:.2f}ms), startpos=None")


def test_mcts_v2_search_and_tree_reuse() -> None:
    ckpt = ROOT / "checkpoints" / "arl2_pro_v21_anneal" / "best.pt"
    if not ckpt.exists():
        ckpt = ROOT / "checkpoints" / "arl2_pro_anneal" / "best.pt"
    assert ckpt.exists(), f"Missing checkpoint: {ckpt}"

    # 1) Verify CUDA Graph vs Eager parity & real positive MLH output
    ev_eager = Arl2GPUEvaluator(ckpt, root_loops=4, leaf_loops=2, use_cuda_graph=False)
    ev_graph = Arl2GPUEvaluator(ev_eager.model, root_loops=4, leaf_loops=2, use_cuda_graph=True, graph_batch_size=32)

    test_fens = [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
        "4r1k1/8/8/8/8/8/4N3/4K3 w - - 0 1",
    ]
    raw_batch = np.stack([np.frombuffer(pack_fen_raw60_debug(f, 0)[0], dtype=np.uint8).copy() for f in test_fens], axis=0)
    l_e, w_e, u_e, m_e = ev_eager.eval_leaf_raw60(raw_batch)
    l_g, w_g, u_g, m_g = ev_graph.eval_leaf_raw60(raw_batch)
    diff_l = float(np.max(np.abs(l_e - l_g)))
    diff_w = float(np.max(np.abs(w_e - w_g)))
    assert diff_l < 0.25 and diff_w < 1e-2, f"CUDA Graph vs Eager mismatch! logits={diff_l}, wdl={diff_w}"
    # Also confirm exact top-1 policy move agreement on all boards
    assert np.array_equal(np.argmax(l_e, axis=-1), np.argmax(l_g, axis=-1)), "Top-1 policy move differs!"
    assert np.all(m_g > 0.0), f"Expected positive real MLH outputs, got {m_g}"
    print(f"[PASS] CUDA Graph vs Eager parity (logits_diff={diff_l:.4f}, wdl_diff={diff_w:.5f}, mlh={[round(float(x),1) for x in m_g]})")

    # 2) Search + Tree Reuse
    mcts = Arl2HybridMCTS(ev_graph, MCTS2Config(simulations=200, batch_size=32, reuse_tree=True, mlh_weight=0.015))
    b = chess.Board()
    r1 = mcts.search(b, simulations=200)
    assert r1.best_move is not None and r1.best_move in b.legal_moves
    assert r1.reused_visits == 0
    print(
        f"[PASS] Search #1: {r1.best_move_san} | sims={r1.simulations} | {r1.elapsed_ms}ms | "
        f"nps={r1.nps:.1f} | unc={r1.root_uncertainty:.4f} | pv={' '.join(r1.pv_san[:5])}"
    )

    b.push(r1.best_move)
    reply_mv = chess.Move.from_uci(r1.pv_uci[1]) if len(r1.pv_uci) >= 2 else next(iter(b.legal_moves))
    b.push(reply_mv)
    r2 = mcts.search(b, simulations=250)
    assert r2.best_move is not None and r2.best_move in b.legal_moves
    assert r2.reused_visits > 0, f"Expected tree reuse > 0, got {r2.reused_visits}"
    print(
        f"[PASS] Search #2 (Tree Reuse after {reply_mv.uci()}): {r2.best_move_san} | "
        f"reused={r2.reused_visits} | new={r2.new_simulations} | total={r2.simulations} | {r2.elapsed_ms}ms"
    )

    # 3) Mate-in-2 solved with 0 GPU batches
    mb = chess.Board("1r4k1/5ppp/8/8/8/8/4QPPP/4R1K1 w - - 0 1")
    rm = mcts.search(mb, simulations=400)
    assert rm.best_move_san == "Qe8+" and rm.gpu_batches == 0 and rm.mate_found == 3, f"Mate failed: {rm}"
    print(f"[PASS] Mate-in-2 instant solve: {rm.best_move_san} | gpu_batches={rm.gpu_batches} | {rm.elapsed_ms:.2f}ms")

    # 4) 1-Ply Mate-Blunder Shield (White to move; f3/g4 blunder into Qh4# - must NOT play f3 or g4!)
    bb = chess.Board("rnbqkbnr/pppp1ppp/8/4p3/6P1/8/PPPPPP1P/RNBQKBNR w KQkq - 0 2")
    rb = mcts.search(bb, simulations=128)
    assert rb.best_move_san != "f3" and rb.best_move_san != "f4", f"Blunder shield failed: {rb.best_move_san}"
    print(f"[PASS] 1-Ply Mate-Blunder Shield: chose {rb.best_move_san} (avoided Fool's mate blunder)")

    # 5) Syzygy probe test (if downloaded)
    if mcts._tb is not None:
        tb_b = chess.Board("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1")
        rs = mcts.search(tb_b, simulations=100)
        assert rs.syzygy_hit and rs.best_move in tb_b.legal_moves
        print(f"[PASS] Syzygy 5-piece exact probe: {rs.best_move_san} (syzygy_hit=True)")
    mcts.close()


def main() -> None:
    assert RUST_MCTS_V2_AVAILABLE, "arl2_mcts_rs is not available!"
    test_raw60_24ch_bit_exact_parity()
    test_mate_solver()
    test_mcts_v2_search_and_tree_reuse()
    print("ALL ARL-2 HYBRID MCTS V2 TESTS PASSED!")


if __name__ == "__main__":
    main()
