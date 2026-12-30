"""Verification tests for Arl-2 v2.1 upgrades (200M pipeline, Fishtest, Parquet, Stage B Full Decay, Loops 1..6)."""

from __future__ import annotations

import json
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
    parse_fishtest_game_v2,
    parse_grouped_parquet_fens,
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

SAMPLE_FISHTEST_PGN = """[Event "Batch 0: v11 vs master"]
[Site "https://tests.stockfishchess.org/tests/view/6b2e6501f71068189eef280b"]
[Date "2026.12.25"]
[Round "1"]
[White "New"]
[Black "Base"]
[Result "1/2-1/2"]
[SetUp "1"]
[FEN "r1bq1rk1/ppppb1pp/4pB2/8/1n6/3BPN2/PPP2PPP/RN1QK2R b KQ - 0 8"]

8... Bxf6 {+0.74/26 4.611s} 9. c3 {-0.72/25 7.324s} Nxd3+ {+0.73/22 1.915s}
10. Qxd3 {-0.69/24 1.567s} d5 {+0.77/27 4.570s} 11. O-O {-0.81/25 4.311s}
Bd7 {+0.78/23 1.593s} 12. Nbd2 {-0.82/28 6.994s} c5 {+0.80/29 6.968s}
13. e4 {-0.84/22 1.541s} Be8 {+0.81/22 1.261s} 1/2-1/2
"""


def test_fishtest_stm_sign_and_mlh() -> None:
    recs = parse_fishtest_game_v2(SAMPLE_FISHTEST_PGN, min_depth=20)
    assert len(recs) >= 8, f"Expected >=8 parsed plies, got {len(recs)}"

    # First move is Black 8... Bxf6 {+0.74/26} -> cp_stm must stay +74 (NOT flipped to -74!)
    b0, r0 = recs[0]
    assert b0.turn == chess.BLACK
    assert int(r0["cp_i16"][0]) == 74, f"Black cp_stm wrong sign: {r0['cp_i16'][0]}"
    assert int(r0["eval_depth"][0]) == 26
    assert 1 <= int(r0["moves_left"][0]) < 250, f"Invalid MLH: {r0['moves_left'][0]}"
    assert int(r0["reply_move"][0]) != MASKED_MOVE, "Expected valid reply_move from next ply"

    # Second move is White 9. c3 {-0.72/25} -> cp_stm must stay -72
    b1, r1 = recs[1]
    assert b1.turn == chess.WHITE
    assert int(r1["cp_i16"][0]) == -72, f"White cp_stm wrong sign: {r1['cp_i16'][0]}"
    assert int(r1["eval_depth"][0]) == 25
    assert int(r1["moves_left"][0]) == int(r0["moves_left"][0]) - 1
    # Also verify streaming gzip chunking roundtrip (1 archive -> chunked worker parse)
    import gzip
    from arl_chess2.data import iter_fishtest_game_chunks, parse_fishtest_game_chunk

    raw_gz = gzip.compress((SAMPLE_FISHTEST_PGN + "\n" + SAMPLE_FISHTEST_PGN).encode("utf-8"))
    chunks = list(iter_fishtest_game_chunks(raw_gz, chunk_size=1))
    assert len(chunks) == 2, f"Expected 2 chunks of 1 game, got {len(chunks)}"
    tr_b, va_b = parse_fishtest_game_chunk(chunks[0], min_depth=20, val_ratio=0.0)
    assert len(tr_b) == len(recs) and len(va_b) == 0
    print(f"[PASS] Fishtest STM sign convention, depth, reply_move, real MLH & gz streaming ({len(recs)} plies)")


def test_parquet_multipv_and_boosts() -> None:
    # 1) Normal Multi-PV Black-to-move position (cp_w = -150 -> cp_stm = +150 for Black)
    fen_b = "rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2"
    # 2) Low-depth position (<25) must be skipped
    fen_low = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1"
    # 3) Endgame position (<=10 pieces) must be kept even with high cp (1200 cp)
    fen_end = "7k/5Q2/6K1/8/8/8/8/8 w - - 0 1"
    # 4) Only-move sharp gap (|PV1 - PV2| = 250 >= 120) must be kept 100%
    fen_sharp = "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4"

    groups = [
        (
            fen_b,
            [
                ("b8c6 f1b5 a7a6", 28, 5000, -150, None),
                ("g8f6 f3e5 d7d6", 28, 5000, -110, None),
                ("d7d6 d2d4 e5d4", 28, 5000, -90, None),
            ],
        ),
        (
            fen_low,
            [("c7c5 g1f3 d7d6", 22, 1000, 30, None)],
        ),
        (
            fen_end,
            [("f7g7", 30, 2000, 1200, None)],
        ),
        (
            fen_sharp,
            [
                ("f3g5 d7d5 e4d5", 26, 4000, 220, None),
                ("d2d3 f8c5 c2c3", 26, 4000, -30, None),
            ],
        ),
    ]

    out = parse_grouped_parquet_fens(
        groups,
        min_depth=25,
        dead_pos_keep=0.0,  # forces endgame test to prove bypass!
        endgame_pieces=10,
        only_move_gap_cp=120.0,
        flat_keep=0.0,
        seed=7,
    )
    assert len(out) == 3, f"Expected 3 kept positions (low skipped, endgame+sharp kept), got {len(out)}"

    from arl_chess2.encoding import SAMPLE_V2_DTYPE

    arrs = [np.frombuffer(b, dtype=SAMPLE_V2_DTYPE)[0] for _, b in out]
    # Check Black cp flip: -150 (White) -> +150 (Black STM)
    r_black = next(a for a in arrs if int(a["eval_depth"]) == 28)
    assert int(r_black["cp_i16"]) == 150, f"Expected Black cp_stm=+150, got {r_black['cp_i16']}"
    assert int(r_black["p1"]) + int(r_black["p2"]) + int(r_black["p3"]) == 255
    assert int(r_black["reply_move"]) != MASKED_MOVE

    # Check endgame was kept despite dead_pos_keep=0.0
    r_end = next(a for a in arrs if int(a["eval_depth"]) == 30)
    assert int(r_end["cp_i16"]) == 1200

    # Check only-move sharp gap kept
    r_sharp = next(a for a in arrs if int(a["eval_depth"]) == 26)
    assert int(r_sharp["p1"]) > int(r_sharp["p2"])
    print("[PASS] Parquet Multi-PV, White/Black sign flip, depth>=25, Endgame & Only-Move boost")


def test_stage_b_exact_steps_and_loops_1_to_6() -> None:
    b = chess.Board()
    mv = encode_move(chess.Move.from_uci("e2e4"), b.turn)
    wdl = np.array([0.4, 0.4, 0.2], dtype=np.float32)

    with tempfile.TemporaryDirectory() as td:
        d = Path(td) / "data"
        ckpt_dir = Path(td) / "ckpt"
        w = ShardWriterV2(d, prefix="train", shard_size=100)
        # Write 40 eval records with depth 22 (filtered out in Stage B)
        for _ in range(40):
            w.add(pack_sample_v2(b, move1=mv, wdl=wdl, eval_depth=22, source_type=SOURCE_EVAL))
        # Write 12 eval records with depth 30 (kept in Stage B)
        for _ in range(12):
            w.add(pack_sample_v2(b, move1=mv, wdl=wdl, eval_depth=30, source_type=SOURCE_EVAL))
        # Write 10 puzzle records Elo 1500 (filtered out) & 4 Elo 2000 (kept)
        for _ in range(10):
            w.add(pack_sample_v2(b, move1=mv, wdl=wdl, puzzle_elo=1500, source_type=SOURCE_PUZZLE))
        for _ in range(4):
            w.add(pack_sample_v2(b, move1=mv, wdl=wdl, puzzle_elo=2000, source_type=SOURCE_PUZZLE))
        w.close()

        ds_b = Arl2ShardDataset([d], split="train", min_eval_depth=28, min_puzzle_elo=1800)
        est = ds_b.estimate_total_samples()
        assert est == 16, f"Expected exact filtered Stage B count 16, got {est}"

        dev = "cuda" if torch.cuda.is_available() else "cpu"
        model = build_model("arl2_mini")
        trainer = Arl2Trainer(
            model=model,
            train_ds=ds_b,
            val_ds=None,
            out_dir=ckpt_dir,
            effective_batch_size=8,
            micro_batch_size=4,
            epochs=1,
            stage="annealing",
            train_loop_choices=[1, 2, 3, 4, 5, 6],
            log_every_steps=1,
            save_every_steps=100,
            device=dev,
        )
        assert trainer.total_steps == 2, f"Expected 2 exact Stage B steps, got {trainer.total_steps}"
        trainer.train()

        rows = [json.loads(l) for l in (ckpt_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        assert len(rows) == 2
        last_lr_mult = float(rows[-1]["lr_mult"])
        assert last_lr_mult <= 0.05, f"Stage B failed to decay fully! last lr_mult={last_lr_mult}"

        # Also verify K=5 and K=6 forward pass on CUDA BF16
        model.eval()
        xb = torch.zeros((2, 24, 8, 8), device=dev, dtype=torch.float32)
        with torch.no_grad():
            o5 = model(xb, num_loops=5, compute_aux=False)
            o6 = model(xb, num_loops=6, compute_aux=False)
        assert int(o5["loops_used"][0].item()) == 5
        assert int(o6["loops_used"][0].item()) == 6
        print(f"[PASS] Stage B exact step count (16->2 steps), full decay lr_mult={last_lr_mult:.4f}, loops K=1..6 ({dev})")


if __name__ == "__main__":
    test_fishtest_stm_sign_and_mlh()
    test_parquet_multipv_and_boosts()
    test_stage_b_exact_steps_and_loops_1_to_6()
    print("ALL ARL-2 V2.1 TESTS PASSED!")
