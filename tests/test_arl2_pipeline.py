"""End-to-end integration tests for Arl-2 data, hybrid resume trainer, puzzle & 0/1-ply eval."""

from __future__ import annotations

import importlib.util
import sys
import tempfile
from pathlib import Path

import chess
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from arl_chess2.data import (  # noqa: E402
    Arl2ShardDataset,
    ShardWriterV2,
    filter_records_for_stage,
    parse_pgn_game_v2,
)
from arl_chess2.encoding import (  # noqa: E402
    MASKED_MOVE,
    SOURCE_EVAL,
    SOURCE_PUZZLE,
    encode_move,
    pack_sample_v2,
)
from arl_chess2.models import build_model  # noqa: E402
from arl_chess2.train import Arl2Trainer  # noqa: E402


def _load_script(name: str):
    path = ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_pgn_game_parser_and_filters() -> None:
    pgn_good = """[Event "Rated Blitz game"]
[WhiteElo "2350"]
[BlackElo "2310"]
[TimeControl "180+2"]
[Result "1-0"]
[Termination "Normal"]

1. e4 { [%eval 0.30] } 1... c5 { [%eval 0.35] } 2. Nf3 { [%eval 0.32] } 2... d6 { [%eval 0.34] } 3. d4 { [%eval 0.33] } 3... cxd4 { [%eval 0.35] } 4. Nxd4 { [%eval 0.36] } 4... Nf6 { [%eval 0.32] } 5. Nc3 { [%eval 0.30] } 5... a6 { [%eval 0.35] } 6. Be3 { [%eval 0.38] } 6... e5 { [%eval 0.30] } 1-0
"""
    recs = parse_pgn_game_v2(pgn_good, min_elo=2200, early_ply_keep=1.0, max_blunder_cp=100.0)
    assert len(recs) >= 8, f"Expected >=8 valid game positions, got {len(recs)}"
    assert int(recs[0]["moves_left"][0]) > 0
    assert int(recs[0]["reply_move"][0]) != MASKED_MOVE

    pgn_low_elo = pgn_good.replace('"2350"', '"1800"')
    assert parse_pgn_game_v2(pgn_low_elo, min_elo=2200) == []

    # Verify Stage B annealing filter keeps only depth>=28 eval and elo>=1800 puzzles
    b = chess.Board()
    m0 = encode_move(next(iter(b.legal_moves)), b.turn)
    r_eval_low = pack_sample_v2(b, move1=m0, wdl=(0.5, 0.3, 0.2), eval_depth=22, source_type=SOURCE_EVAL)
    r_eval_hi = pack_sample_v2(b, move1=m0, wdl=(0.5, 0.3, 0.2), eval_depth=30, source_type=SOURCE_EVAL)
    r_puz_low = pack_sample_v2(b, move1=m0, wdl=(0.9, 0.08, 0.02), puzzle_elo=1200, source_type=SOURCE_PUZZLE)
    r_puz_hi = pack_sample_v2(b, move1=m0, wdl=(0.9, 0.08, 0.02), puzzle_elo=2100, source_type=SOURCE_PUZZLE)
    combo = np.concatenate([r_eval_low, r_eval_hi, r_puz_low, r_puz_hi], axis=0)
    kept = filter_records_for_stage(combo, min_eval_depth=28, min_puzzle_elo=1800)
    assert kept.shape[0] == 2, f"Expected 2 Stage-B records, got {kept.shape[0]}"
    print(f"[PASS] PGN v2 parser ({len(recs)} pos) & Stage B annealing filter (4 -> 2)")


def test_cross_hardware_resume_and_annealing() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    with tempfile.TemporaryDirectory() as td:
        data_dir = Path(td) / "data"
        ckpt_dir = Path(td) / "ckpt"
        sync_dir = Path(td) / "drive_sync"
        ann_dir = Path(td) / "ckpt_anneal"

        tw = ShardWriterV2(data_dir, prefix="train", shard_size=100)
        vw = ShardWriterV2(data_dir, prefix="val", shard_size=50)
        b = chess.Board()
        legal = list(b.legal_moves)
        for i in range(64):
            mv = legal[i % len(legal)]
            m1 = encode_move(mv, b.turn)
            tmp = b.copy(stack=False)
            tmp.push(mv)
            rm = encode_move(next(iter(tmp.legal_moves)), tmp.turn)
            rec = pack_sample_v2(
                b,
                move1=m1,
                reply_move=rm,
                wdl=(0.55, 0.30, 0.15),
                moves_left=40,
                eval_depth=28 if i % 2 == 0 else 22,
                cp_stm=45.0,
                puzzle_elo=0,
                source_type=SOURCE_EVAL,
            )
            tw.add(rec)
            if i < 16:
                vw.add(rec)
        tw.close()
        vw.close()

        train_ds = Arl2ShardDataset([data_dir], split="train")
        val_ds = Arl2ShardDataset([data_dir], split="val")

        # Phase 1: Simulate Colab GPU (micro_batch=8, effective_batch=16 -> grad_accum=2)
        t1 = Arl2Trainer(
            model=build_model("arl2_mini"),
            train_ds=train_ds,
            val_ds=val_ds,
            out_dir=ckpt_dir,
            effective_batch_size=16,
            micro_batch_size=8,
            epochs=3,
            max_steps=3,
            save_every_steps=2,
            log_every_steps=1,
            drive_sync_dir=sync_dir,
            device=device,
        )
        r1 = t1.train()
        assert r1["global_step"] == 3
        assert (ckpt_dir / "latest.pt").exists()
        assert (sync_dir / "latest.pt").exists()

        # Phase 2: Resume seamlessly on "Laptop" (DIFFERENT micro_batch=4, SAME effective_batch=16 -> grad_accum=4!)
        t2 = Arl2Trainer(
            model=build_model("arl2_mini"),
            train_ds=train_ds,
            val_ds=val_ds,
            out_dir=ckpt_dir,
            effective_batch_size=16,
            micro_batch_size=4,
            epochs=3,
            max_steps=6,
            save_every_steps=3,
            log_every_steps=1,
            device=device,
        )
        t2.resume_from(ckpt_dir / "latest.pt")
        assert t2.global_step == 3
        assert t2.grad_accum == 4
        r2 = t2.train()
        assert r2["global_step"] == 6

        # Phase 3: Stage B Annealing (depth >= 28 filter, init from latest.pt)
        ann_ds = Arl2ShardDataset([data_dir], split="train", min_eval_depth=28)
        t3 = Arl2Trainer(
            model=build_model("arl2_mini"),
            train_ds=ann_ds,
            val_ds=val_ds,
            out_dir=ann_dir,
            effective_batch_size=16,
            micro_batch_size=8,
            epochs=2,
            stage="annealing",
            max_steps=2,
            log_every_steps=1,
            device=device,
        )
        t3.load_weights_only(ckpt_dir / "latest.pt")
        r3 = t3.train()
        assert r3["global_step"] == 2
        assert (ann_dir / "best.pt").exists() or (ann_dir / "latest.pt").exists()

        # Verify bench_puzzles.py and eval_v2.py (0ply & 1ply Mate-in-1!)
        bp = _load_script("bench_puzzles")
        ev = _load_script("eval_v2")
        dev_obj = torch.device(device)
        m_loaded, _ = bp.load_arl2_checkpoint(ckpt_dir / "latest.pt", dev_obj)

        sample_puzzles = [
            {
                "FEN": "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR b KQkq - 3 3",
                "Moves": "g7g6 h5f3",
                "Rating": "1500",
            },
            {
                "FEN": "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4",
                "Moves": "a7a6 h5f7",
                "Rating": "1200",
            },
        ]
        res_k1 = bp.evaluate_puzzles(m_loaded, sample_puzzles[:1], device=dev_obj, num_loops=1)
        res_ad = bp.evaluate_puzzles(m_loaded, sample_puzzles[:1], device=dev_obj, adaptive=True, k_min=2, k_max=4)
        assert res_k1["puzzles"] == 1 and res_ad["puzzles"] == 1

        # 0-ply & 1-ply player checks (1-ply MUST find Qxf7# immediately!)
        p0 = ev.Arl2Player(m_loaded, device=dev_obj, mode="0ply", num_loops=2)
        p1 = ev.Arl2Player(m_loaded, device=dev_obj, mode="1ply", num_loops=2, top_k=8)
        b_start = chess.Board()
        mv0, info0 = p0.select_move(b_start)
        assert mv0 in b_start.legal_moves and info0["mode"] == "0ply"

        b_mate = chess.Board("r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4")
        mv1, info1 = p1.select_move(b_mate)
        b_mate.push(mv1)
        assert b_mate.is_checkmate(), f"1-ply player missed Mate-in-1! Chose {mv1}"
        assert info1["mode"] == "1ply_mate"

        mv_s, info_s = p1.select_move(b_start)
        assert mv_s in b_start.legal_moves and info_s["mode"] == "1ply"

    print(
        f"[PASS] Cross-hardware resume (micro 8 -> 4, eff=16, Drive sync), "
        f"Stage B annealing, puzzle bench & 0ply/1ply eval (dev={device})!"
    )


def main() -> None:
    test_pgn_game_parser_and_filters()
    test_cross_hardware_resume_and_annealing()
    print("ALL ARL-2 PIPELINE TESTS PASSED!")


if __name__ == "__main__":
    main()
