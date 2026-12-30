"""Head-to-head benchmark: arl2_mcts_rs (v2 Hybrid) vs arl_mcts_rs (v1) on Arl-2 Pro weights.

PayTrizz Research (https://paytrizz.com)
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import chess
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
import os
ARL1_ROOT = Path(os.environ.get("ARL1_ROOT") or (ROOT.parent / "Chess"))
for p in (str(ROOT / "src"), str(ARL1_ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from arl_chess.encoding.board import unpack_raw36_to_tensor_gpu  # noqa: E402
from arl_chess.search.mcts import MCTSConfig  # noqa: E402
from arl_chess.search.rust_mcts import RustBatchedMCTS  # noqa: E402

from arl_chess2.encoding.board import compute_tactical_bitboards  # noqa: E402
from arl_chess2.search import Arl2GPUEvaluator, Arl2HybridMCTS, MCTS2Config  # noqa: E402

OPENINGS = [
    ("Italian", ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4"]),
    ("Sicilian", ["e2e4", "c7c5", "g1f3", "d7d6", "d2d4"]),
    ("QGD", ["d2d4", "d7d5", "c2c4", "e7e6"]),
    ("Caro-Kann", ["e2e4", "c7c6", "d2d4", "d7d5"]),
    ("English", ["c2c4", "e7e5", "b1c3", "g8f6"]),
]

_BITS: dict[torch.device, torch.Tensor] = {}
_BYTES: dict[torch.device, torch.Tensor] = {}


def _raw36_to_24ch_v1(raw36: np.ndarray, device: torch.device) -> torch.Tensor:
    """Legacy v1 raw36 -> 24ch path (Python board reconstruction) for apples-to-apples speed comparison."""
    raw = np.ascontiguousarray(raw36, dtype=np.uint8)
    bsz = int(raw.shape[0])
    x20 = unpack_raw36_to_tensor_gpu(raw, device)
    tac = np.zeros((bsz, 3), dtype=np.uint64)
    chk = np.zeros((bsz,), dtype=np.float32)
    b = chess.Board(None)
    b.turn = chess.WHITE
    for i in range(bsz):
        sq_b = raw[i, :32]
        w_occ = b_occ = pawns = knights = bishops = rooks = queens = kings = 0
        for bi in range(32):
            v = int(sq_b[bi])
            if not v:
                continue
            for ni in (0, 1):
                code = (v & 0x0F) if ni == 0 else ((v >> 4) & 0x0F)
                if not code:
                    continue
                bit = 1 << ((bi << 1) | ni)
                if code <= 6:
                    w_occ |= bit
                    pt = code
                else:
                    b_occ |= bit
                    pt = code - 6
                if pt == 1:
                    pawns |= bit
                elif pt == 2:
                    knights |= bit
                elif pt == 3:
                    bishops |= bit
                elif pt == 4:
                    rooks |= bit
                elif pt == 5:
                    queens |= bit
                else:
                    kings |= bit
        b.pawns, b.knights, b.bishops, b.rooks, b.queens, b.kings = pawns, knights, bishops, rooks, queens, kings
        b.occupied_co[chess.WHITE], b.occupied_co[chess.BLACK], b.occupied = w_occ, b_occ, w_occ | b_occ
        oa, da, pn, ic = compute_tactical_bitboards(b)
        tac[i, 0], tac[i, 1], tac[i, 2] = oa, da, pn
        if ic:
            chk[i] = 1.0
    if device not in _BITS:
        _BITS[device] = torch.arange(64, dtype=torch.int64, device=device).view(1, 64)
        _BYTES[device] = (torch.arange(8, dtype=torch.int64, device=device) * 8).view(1, 8)
    raw_bb = torch.from_numpy(tac.view(np.uint8).reshape(bsz, 3, 8)).to(device, non_blocking=True)
    x4 = torch.zeros((bsz, 4, 64), dtype=torch.float32, device=device)
    x4[:, 0, :] = torch.from_numpy(chk).to(device, non_blocking=True).unsqueeze(1)
    for po in range(3):
        val = (raw_bb[:, po, :].to(torch.int64) << _BYTES[device]).sum(dim=1, keepdim=True)
        x4[:, 1 + po, :] = ((val >> _BITS[device]) & 1).to(torch.float32)
    return torch.cat([x20, x4.view(bsz, 4, 8, 8)], dim=1)


class V1Arl2Adapter:
    def __init__(self, model: torch.nn.Module, device: torch.device, use_bf16: bool, num_loops: int = 2) -> None:
        self.model = model
        self.device = device
        self.use_bf16 = use_bf16
        self.num_loops = num_loops
        self.gpu_batches = 0
        self.gpu_evals = 0

    @torch.inference_mode()
    def evaluate_raw36_batch(self, raw36: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = _raw36_to_24ch_v1(raw36, self.device)
        with torch.amp.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.use_bf16):
            out = self.model(x, num_loops=self.num_loops, compute_aux=False)
        logits = np.ascontiguousarray(out["policy_logits"].float().cpu().numpy(), dtype=np.float32)
        wdl_raw = torch.softmax(out["wdl_logits"].float(), dim=-1).cpu().numpy()
        hl_wp = out["win_prob"].squeeze(-1).float().cpu().numpy()
        if hl_wp.ndim == 0:
            hl_wp = np.array([float(hl_wp)], dtype=np.float32)
        wp = np.clip(0.5 * (wdl_raw[:, 0] + 0.5 * wdl_raw[:, 1]) + 0.5 * hl_wp, 0.0, 1.0)
        d = np.minimum(wdl_raw[:, 1], 2.0 * np.minimum(wp, 1.0 - wp))
        w = np.clip(wp - 0.5 * d, 0.0, 1.0)
        l = np.clip((1.0 - wp) - 0.5 * d, 0.0, 1.0)
        wdl = np.stack([w, d, l], axis=-1)
        wdl /= np.clip(wdl.sum(axis=-1, keepdims=True), 1e-9, None)
        return logits, np.ascontiguousarray(wdl, dtype=np.float32)


def main() -> None:
    ckpt = ROOT / "checkpoints" / "arl2_pro_anneal" / "best.pt"
    ev_v2 = Arl2GPUEvaluator(ckpt, root_loops=6, leaf_loops=2, use_compile=False)
    ev_v1 = V1Arl2Adapter(ev_v2.model, ev_v2.device, ev_v2.use_bf16, num_loops=2)

    # Warmup GPU
    b_warm = chess.Board()
    mcts_v2 = Arl2HybridMCTS(
        ev_v2,
        MCTS2Config(
            simulations=800,
            batch_size=32,
            policy_temp=1.35,
            uncertainty_beta=2.0,
            mlh_weight=0.0,
            reuse_tree=True,
            smart_pruning=True,
            mate_solver_nodes=4000,
        ),
    )
    mcts_v1 = RustBatchedMCTS(ev_v1, MCTSConfig(simulations=800, batch_size=32, temperature=0.0), cache_capacity=200_000)
    mcts_v2.search(b_warm, simulations=64)
    mcts_v1.search(b_warm, simulations=64)
    mcts_v2.clear_cache()
    mcts_v1.clear_cache()

    # 1) Pure NPS comparison (no tree reuse, no smart pruning, fixed 800 sims)
    bench_fens = [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
        "r2q1rk1/pp2ppbp/2np1np1/2p5/4P3/2NP1NP1/PPP2PBP/R1BQ1RK1 w - - 0 8",
    ]
    v2_nps_list, v1_nps_list = [], []
    for fen in bench_fens:
        b = chess.Board(fen)
        mcts_v2.clear_cache()
        mcts_v2.cfg.reuse_tree = False
        mcts_v2.cfg.smart_pruning = False
        r2 = mcts_v2.search(b, simulations=800)
        v2_nps_list.append(r2.nps)
        mcts_v1.clear_cache()
        r1 = mcts_v1.search(b, simulations=800)
        v1_nps_list.append(r1.nps)
    mcts_v2.cfg.reuse_tree = True
    mcts_v2.cfg.smart_pruning = True
    avg_v2_nps = sum(v2_nps_list) / len(v2_nps_list)
    avg_v1_nps = sum(v1_nps_list) / len(v1_nps_list)
    print(
        f"[NPS @ 800 sims, fresh cache] v1={avg_v1_nps:.1f} NPS | v2={avg_v2_nps:.1f} NPS | "
        f"speedup={avg_v2_nps/max(1.0, avg_v1_nps):.2f}x",
        flush=True,
    )

    # 2) Paired 10-game A/B match (equal 400ms/move time budget? Use equal 400ms budget for v2 vs matching sims for v1!)
    # Even fairer: measure v1 at fixed 400ms-equivalent sims (or fixed 400 sims) AND v2 at same 400ms time budget
    v1_sims_eq = int(max(120, min(600, round(avg_v1_nps * 0.45))))
    print(f"\n[A/B MATCH: 10 Games Paired] v2 Hybrid (450ms/move + reuse + mate-solver) vs v1 ({v1_sims_eq} sims ~= 450ms/move)", flush=True)

    w, d, l = 0, 0, 0
    v2_ms_sum, v1_ms_sum, v2_moves, v1_moves, v2_reused_sum = 0.0, 0.0, 0, 0, 0
    for op_name, op_moves in OPENINGS:
        for v2_is_white in (True, False):
            mcts_v2.clear_tree()
            mcts_v2.clear_cache()
            mcts_v1.clear_cache()
            board = chess.Board()
            for u in op_moves:
                board.push_uci(u)
            t_g = time.monotonic()
            while not board.is_game_over(claim_draw=True) and board.ply() < 180:
                if (board.turn == chess.WHITE) == v2_is_white:
                    res = mcts_v2.search(board, simulations=1600, time_budget_ms=450.0, max_time_ms=700.0)
                    mv = res.best_move
                    v2_ms_sum += res.elapsed_ms
                    v2_moves += 1
                    v2_reused_sum += res.reused_visits
                else:
                    res = mcts_v1.search(board, simulations=v1_sims_eq, temperature=0.0)
                    mv = res.best_move
                    v1_ms_sum += res.elapsed_ms
                    v1_moves += 1
                assert mv is not None, f"Engine returned None move on non-terminal board: {board.fen()}"
                board.push(mv)
            res_str = board.result(claim_draw=True)
            if res_str == "1/2-1/2" or res_str == "*":
                d += 1
                tag = "D"
            elif (res_str == "1-0" and v2_is_white) or (res_str == "0-1" and not v2_is_white):
                w += 1
                tag = "W"
            else:
                l += 1
                tag = "L"
            side = "W" if v2_is_white else "B"
            print(
                f"  Game {w+d+l:2d}/10 | {op_name:10s} ({side}) -> {res_str:7s} [{tag}] | ply={board.ply():3d} | {time.monotonic()-t_g:.1f}s",
                flush=True,
            )

    n = w + d + l
    score = (w + 0.5 * d) / max(1, n)
    if 0.0 < score < 1.0:
        elo_diff = -400.0 * math.log10(1.0 / score - 1.0)
    else:
        elo_diff = 400.0 if score == 1.0 else -400.0
    print(
        f"\n[RESULT] arl2_mcts_rs v2 vs v1: {w}W - {d}D - {l}L | score={score*100:.1f}% | est_diff={elo_diff:+.1f} Elo\n"
        f"[TIME]   v2 avg={v2_ms_sum/max(1,v2_moves):.1f}ms/move (avg reused={v2_reused_sum/max(1,v2_moves):.1f} visits) | "
        f"v1 avg={v1_ms_sum/max(1,v1_moves):.1f}ms/move",
        flush=True,
    )


if __name__ == "__main__":
    main()
