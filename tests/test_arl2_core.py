"""Core verification suite for Arl-2 (Adaptive Latent-Depth Looped Chessformer)."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import chess
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from arl_chess2.data import (  # noqa: E402
    ShardWriterV2,
    load_shard_v2,
    parse_eval_db_record_v2,
    parse_puzzle_row_v2,
)
from arl_chess2.encoding import (  # noqa: E402
    INPUT_CHANNELS,
    MASKED_MOVE,
    SAMPLE_V2_DTYPE,
    SOURCE_EVAL,
    SOURCE_PUZZLE,
    board_to_tensor_24ch,
    canonical_fen_hash,
    decode_move,
    hl_gauss_targets,
    legal_move_mask,
    pack_sample_v2,
    unpack_batch_v2_to_tensor_gpu,
)
from arl_chess2.models import MODEL_PRESETS, build_model  # noqa: E402
from arl_chess2.train import Arl2MultiTaskLoss, build_muon_adamw_optimizer, get_wsd_lr_multiplier  # noqa: E402


TEST_FENS = [
    chess.STARTING_FEN,
    "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq e6 0 2",
    "r3k2r/pppq1ppp/2npbn2/2b1p3/2B1P3/2NP1N2/PPPBQPPP/R3K2R w KQkq - 4 8",
    "r3k2r/pppq1ppp/2npbn2/2b1p3/2B1P3/2NP1N2/PPPBQPPP/R3K2R b KQkq - 4 8",
    "4k3/4Q3/4K3/8/8/8/8/8 b - - 0 1",  # Black in check
    "4r1k1/8/8/8/8/8/4R3/4K3 w - - 0 1",  # White rook pinned on e-file
    "4k3/8/8/4r3/8/8/4B3/4K3 w - - 0 1",  # White bishop pinned on e-file
    "3rk3/4P3/8/8/8/8/8/4K3 w - - 0 1",  # White pawn promotion
    "4k3/8/8/8/8/8/4p3/3RK3 b - - 0 1",  # Black pawn promotion
    "r1bqkb1r/pppp1Qpp/2n2n2/4p3/2B1P3/8/PPPP1PPP/RNB1K1NR b KQkq - 0 4",  # Mate position
]


def test_dtype_and_24ch_parity() -> None:
    assert SAMPLE_V2_DTYPE.itemsize == 80, f"Got {SAMPLE_V2_DTYPE.itemsize}"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cpu_tensors = []
    recs = []
    for idx, fen in enumerate(TEST_FENS):
        b = chess.Board(fen)
        rep = idx % 3
        cpu_tensors.append(board_to_tensor_24ch(b, repetition=rep))
        m_idx = 0
        recs.append(
            pack_sample_v2(
                b,
                move1=m_idx,
                wdl=(0.5, 0.3, 0.2),
                repetition=rep,
                source_type=SOURCE_EVAL,
            )
        )

    batch = np.concatenate(recs, axis=0)
    cpu_stack = np.stack(cpu_tensors, axis=0)
    gpu_stack = unpack_batch_v2_to_tensor_gpu(batch, device=device, dtype=torch.float32).cpu().numpy()
    max_diff = float(np.abs(cpu_stack - gpu_stack).max())
    assert gpu_stack.shape == (len(TEST_FENS), INPUT_CHANNELS, 8, 8)
    assert max_diff == 0.0, f"CPU vs GPU 24-ch unpack mismatch! max_diff={max_diff}"

    # Zero-leakage FEN hash stability across different move counters
    b1 = chess.Board("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1")
    b2 = chess.Board("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 4 12")
    assert canonical_fen_hash(b1) == canonical_fen_hash(b2)
    print(f"[PASS] 80B dtype & 24-ch CPU/GPU bitwise parity ({len(TEST_FENS)} FENs, max_diff={max_diff}, dev={device})")


def test_hl_gauss_and_streamers() -> None:
    # HL-Gauss distribution check
    y = torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0])
    dist = hl_gauss_targets(y, num_bins=64, sigma=0.04)
    assert dist.shape == (5, 64)
    assert torch.allclose(dist.sum(dim=-1), torch.ones(5), atol=1e-5)

    # Eval DB v2 Multi-PV parser
    sample_eval = {
        "fen": chess.STARTING_FEN,
        "evals": [
            {"depth": 18, "knodes": 1000, "pvs": [{"cp": 20, "line": "e2e4 e7e5"}]},
            {
                "depth": 28,
                "knodes": 50000,
                "pvs": [
                    {"cp": 35, "line": "e2e4 c7c5 g1f3"},
                    {"cp": 30, "line": "d2d4 d7d5 c2c4"},
                    {"cp": 15, "line": "c2c4 e7e5"},
                ],
            },
        ],
    }
    parsed = parse_eval_db_record_v2(sample_eval, min_depth=22)
    assert parsed is not None
    b_ev, rec_ev = parsed
    assert int(rec_ev["eval_depth"][0]) == 28
    assert int(rec_ev["p1"][0]) + int(rec_ev["p2"][0]) + int(rec_ev["p3"][0]) == 255
    assert int(rec_ev["move2"][0]) != MASKED_MOVE and int(rec_ev["move3"][0]) != MASKED_MOVE
    assert int(rec_ev["reply_move"][0]) != MASKED_MOVE
    mv1 = decode_move(int(rec_ev["move1"][0]), b_ev.turn, b_ev)
    assert mv1 == chess.Move.from_uci("e2e4")

    # Puzzle v2 parser (quality gates + multi-step solution + upsampling)
    noisy_row = {
        "FEN": "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3",
        "Moves": "f6e4 d1e2 e4f6",
        "Rating": "1950",
        "Popularity": "40",  # too low -> reject
        "NbPlays": "100",
        "Themes": "fork mateIn2",
    }
    assert parse_puzzle_row_v2(noisy_row) == []

    good_row = {
        "FEN": "r2qkb1r/ppp2ppp/2n1bn2/3pp3/4P3/2NP1N2/PPP2PPP/R1BQKB1R w KQkq - 0 6",
        "Moves": "e4d5 f6d5 c3d5 d8d5",
        "Rating": "1850",
        "Popularity": "92",
        "NbPlays": "1200",
        "Themes": "fork endgame",
    }
    puz_items = parse_puzzle_row_v2(good_row, min_rating=1100, min_popularity=70, min_plays=50)
    assert len(puz_items) >= 1
    b_p, rec_p, wt = puz_items[0]
    assert wt == 2
    assert int(rec_p["puzzle_elo"][0]) == 1850
    assert ((int(rec_p["meta"][0][3]) >> 3) & 0x03) == SOURCE_PUZZLE
    assert legal_move_mask(b_p)[int(rec_p["move1"][0])]

    # Atomic shard write + reload check
    with tempfile.TemporaryDirectory() as td:
        sw = ShardWriterV2(td, prefix="test", shard_size=10)
        sw.add(rec_ev)
        sw.add(rec_p)
        shards = sw.close()
        assert len(shards) == 1
        loaded = load_shard_v2(Path(td) / shards[0])
        assert loaded.shape == (2,)
        assert loaded.dtype == SAMPLE_V2_DTYPE

    print(f"[PASS] HL-Gauss, Multi-PV Eval v2, Puzzle v2 quality gates & atomic 80B shards (p1/p2/p3={int(rec_ev['p1'][0])}/{int(rec_ev['p2'][0])}/{int(rec_ev['p3'][0])})")


def test_presets_adaptive_and_overfit() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    print("=== Arl-2 Looped Chessformer Presets ===")
    for name in MODEL_PRESETS:
        m = build_model(name).to(device)
        params = m.count_parameters()
        x = torch.randn(2, INPUT_CHANNELS, 8, 8, device=device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            out = m(x, num_loops=2, compute_aux=True)
        assert out["policy_logits"].shape == (2, 1858)
        assert out["reply_logits"].shape == (2, 1858)
        assert out["wdl_logits"].shape == (2, 3)
        assert out["hl_value_logits"].shape == (2, 64)
        assert out["win_prob"].shape == (2, 1)
        assert out["uncertainty_pred"].shape == (2, 1)
        assert out["mlh_pred"].shape == (2, 1)
        print(f"  {name:10s}: {params:>10,} params ({params/1e6:.2f}M) | BF16 forward OK")
        del m

    # Variable loop & adaptive test-time thinking + compute_aux=False fast-path
    mini = build_model("arl2_mini").to(device)
    x_var = torch.randn(4, INPUT_CHANNELS, 8, 8, device=device)
    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
        out_k1 = mini(x_var, num_loops=1, compute_aux=False)
        out_k4 = mini(x_var, num_loops=4, compute_aux=False)
        out_ad = mini.forward_adaptive(x_var, k_min=2, k_max=5, uncertainty_threshold=0.01)
    assert "reply_logits" not in out_k1 and "mlh_pred" not in out_k1
    assert int(out_k1["loops_used"][0]) == 1 and int(out_k4["loops_used"][0]) == 4
    assert int(out_ad["loops_used"].min()) >= 2 and int(out_ad["loops_used"].max()) <= 5

    # 25-step Muon + AdamW overfit check on 8 real FENs
    boards = [chess.Board(f) for f in TEST_FENS[:8]]
    recs = []
    for b in boards:
        legal = list(b.legal_moves)
        if not legal:
            b = chess.Board()
            legal = list(b.legal_moves)
        from arl_chess2.encoding import encode_move

        m1 = encode_move(legal[0], b.turn)
        m2 = encode_move(legal[1], b.turn) if len(legal) > 1 else MASKED_MOVE
        tmp = b.copy(stack=False)
        tmp.push(legal[0])
        rep_m = encode_move(next(iter(tmp.legal_moves)), tmp.turn) if tmp.legal_moves.count() > 0 else MASKED_MOVE
        recs.append(
            pack_sample_v2(
                b,
                move1=m1,
                move2=m2,
                reply_move=rep_m,
                p1=200 if m2 != MASKED_MOVE else 255,
                p2=55 if m2 != MASKED_MOVE else 0,
                wdl=(0.6, 0.3, 0.1),
                moves_left=40,
                eval_depth=28,
                cp_stm=120.0,
                source_type=SOURCE_EVAL,
            )
        )
    batch = np.concatenate(recs, axis=0)
    xb = unpack_batch_v2_to_tensor_gpu(batch, device=device, dtype=torch.float32)
    targets = {
        "move1": torch.from_numpy(batch["move1"].copy()).to(device),
        "move2": torch.from_numpy(batch["move2"].copy()).to(device),
        "move3": torch.from_numpy(batch["move3"].copy()).to(device),
        "reply_move": torch.from_numpy(batch["reply_move"].copy()).to(device),
        "p1": torch.from_numpy(batch["p1"].copy()).to(device),
        "p2": torch.from_numpy(batch["p2"].copy()).to(device),
        "p3": torch.from_numpy(batch["p3"].copy()).to(device),
        "wdl": torch.from_numpy(batch["wdl"].astype(np.float32) / 255.0).to(device),
        "cp_i16": torch.from_numpy(batch["cp_i16"].copy()).to(device),
        "moves_left": torch.from_numpy(batch["moves_left"].copy()).to(device),
    }

    criterion = Arl2MultiTaskLoss()
    muon_opt, adam_opt = build_muon_adamw_optimizer(mini, muon_lr=0.015, adam_lr=1e-3, weight_decay=0.0)
    mini.train()
    first_loss = None
    last_loss = None
    last_acc = 0.0
    for step in range(30):
        mult = get_wsd_lr_multiplier(step, 30, warmup_ratio=0.1, decay_ratio=0.2)
        for g in muon_opt.param_groups:
            g["lr"] = 0.015 * mult
        for g in adam_opt.param_groups:
            g["lr"] = 1e-3 * mult
        muon_opt.zero_grad(set_to_none=True)
        adam_opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            outs = mini(xb, num_loops=2, compute_aux=True)
            loss, metrics = criterion(outs, targets)
        assert torch.isfinite(loss), f"Non-finite loss at step {step}: {loss}"
        loss.backward()
        torch.nn.utils.clip_grad_norm_(mini.parameters(), 1.0)
        muon_opt.step()
        adam_opt.step()
        if first_loss is None:
            first_loss = metrics["loss"]
        last_loss = metrics["loss"]
        last_acc = metrics["top1_acc"]

    assert last_loss < first_loss * 0.5, f"Overfit did not drop sharply: {first_loss:.3f} -> {last_loss:.3f}"
    print(f"[PASS] Variable loops + adaptive thinking + Muon/AdamW overfit: {first_loss:.3f} -> {last_loss:.3f} (top1={last_acc*100:.1f}%)")


def main() -> None:
    test_dtype_and_24ch_parity()
    test_hl_gauss_and_streamers()
    test_presets_adaptive_and_overfit()
    print("ALL ARL-2 CORE TESTS PASSED!")


if __name__ == "__main__":
    main()
