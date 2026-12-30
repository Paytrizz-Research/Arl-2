"""Zero-tree-search evaluator for Arl-2: 0-Ply Policy AND 1-Ply Batched Value Reranking.

Supports:
  - 0ply: single forward pass (fixed K or Adaptive Latent Loops), masked argmax(policy_logits).
  - 1ply: evaluates top-K legal policy candidates' successor boards in 1 GPU batch (0 MCTS tree),
          picks instant checkmate if available, otherwise maximizes (-opp_win_prob + prior_tiebreak).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import chess
import chess.engine
import chess.pgn
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from arl_chess2.encoding import board_to_tensor_24ch, decode_move, encode_move, legal_move_mask  # noqa: E402
from arl_chess2.models import LoopedChessformerConfig, build_model  # noqa: E402

OPENING_SUITE: list[tuple[str, list[str]]] = [
    ("Italian", ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4"]),
    ("RuyLopez", ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5"]),
    ("SicilianOpen", ["e2e4", "c7c5", "g1f3", "d7d6", "d2d4"]),
    ("French", ["e2e4", "e7e6", "d2d4", "d7d5"]),
    ("CaroKann", ["e2e4", "c7c6", "d2d4", "d7d5"]),
    ("QGD", ["d2d4", "d7d5", "c2c4", "e7e6"]),
    ("Slav", ["d2d4", "d7d5", "c2c4", "c7c6"]),
    ("KID", ["d2d4", "g8f6", "c2c4", "g7g6"]),
    ("English", ["c2c4", "e7e5", "b1c3", "g8f6"]),
    ("London", ["d2d4", "d7d5", "g1f3", "g8f6", "c1f4"]),
]


class Arl2Player:
    def __init__(
        self,
        model,
        *,
        device: torch.device,
        mode: str = "1ply",
        num_loops: int = 2,
        adaptive: bool = False,
        k_min: int = 2,
        k_max: int = 6,
        uncertainty_threshold: float = 0.08,
        top_k: int = 12,
        prior_weight: float = 0.04,
    ) -> None:
        self.model = model.eval()
        self.device = device
        self.mode = mode.lower()
        self.num_loops = int(num_loops)
        self.adaptive = bool(adaptive)
        self.k_min = int(k_min)
        self.k_max = int(k_max)
        self.uncertainty_threshold = float(uncertainty_threshold)
        self.top_k = max(2, int(top_k))
        self.prior_weight = float(prior_weight)
        self.use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    @torch.no_grad()
    def _forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        with torch.amp.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.use_bf16):
            if self.adaptive:
                return self.model.forward_adaptive(
                    x,
                    k_min=self.k_min,
                    k_max=self.k_max,
                    uncertainty_threshold=self.uncertainty_threshold,
                    compute_aux=False,
                )
            return self.model(x, num_loops=self.num_loops, compute_aux=False)

    @torch.no_grad()
    def select_move(self, board: chess.Board) -> tuple[chess.Move, dict[str, Any]]:
        legal = list(board.legal_moves)
        if not legal:
            raise ValueError("No legal moves available")
        if len(legal) == 1:
            return legal[0], {"mode": "forced", "loops": 0, "win_prob": 0.5}

        # Instant checkmate check in 1ply mode
        if self.mode == "1ply":
            for mv in legal:
                board.push(mv)
                is_m = board.is_checkmate()
                board.pop()
                if is_m:
                    return mv, {"mode": "1ply_mate", "loops": 0, "win_prob": 1.0}

        x = torch.from_numpy(board_to_tensor_24ch(board)).unsqueeze(0).to(self.device)
        out = self._forward(x)
        logits = out["policy_logits"][0].float().cpu().numpy()
        mask = legal_move_mask(board)
        logits[~mask] = -1e9
        probs = F.softmax(torch.from_numpy(logits), dim=-1).numpy()
        loops_used = int(out["loops_used"][0].item())
        root_wp = float(out["win_prob"][0].item())
        root_unc = float(out["uncertainty_pred"][0].item())

        if self.mode == "0ply":
            best_idx = int(np.argmax(logits))
            mv = decode_move(best_idx, board.turn, board)
            return mv, {
                "mode": "0ply",
                "loops": loops_used,
                "win_prob": round(root_wp, 4),
                "uncertainty": round(root_unc, 4),
                "policy_prob": round(float(probs[best_idx]), 4),
            }

        # 1-Ply Batched Value Reranking (still 0 MCTS tree search!)
        k = min(self.top_k, len(legal))
        cand_indices = np.argsort(logits)[-k:][::-1]
        cand_moves: list[chess.Move] = []
        cand_priors: list[float] = []
        cand_is_draw: list[bool] = []
        succ_tensors: list[np.ndarray] = []

        for idx in cand_indices:
            mv = decode_move(int(idx), board.turn, board)
            if mv not in board.legal_moves:
                continue
            cand_moves.append(mv)
            cand_priors.append(float(probs[idx]))
            b_next = board.copy(stack=True)
            b_next.push(mv)
            is_draw = (
                b_next.is_stalemate()
                or b_next.is_insufficient_material()
                or b_next.is_fifty_moves()
                or b_next.is_repetition(3)
                or b_next.can_claim_threefold_repetition()
            )
            cand_is_draw.append(is_draw)
            if not is_draw:
                succ_tensors.append(board_to_tensor_24ch(b_next))

        if not cand_moves:
            return legal[0], {"mode": "fallback", "loops": loops_used, "win_prob": round(root_wp, 4)}

        opp_wp_iter = iter(())
        if succ_tensors:
            xb = torch.from_numpy(np.stack(succ_tensors, axis=0)).to(self.device)
            succ_out = self._forward(xb)
            opp_wp_arr = succ_out["win_prob"].squeeze(-1).float().cpu().numpy()
            if opp_wp_arr.ndim == 0:
                opp_wp_arr = np.array([float(opp_wp_arr)], dtype=np.float32)
            opp_wp_iter = iter(opp_wp_arr.tolist())

        best_score = -1e9
        best_mv = cand_moves[0]
        best_wp = 0.5
        for mv, pr, is_draw in zip(cand_moves, cand_priors, cand_is_draw):
            if is_draw:
                my_wp = 0.5
            else:
                owp = float(next(opp_wp_iter))
                my_wp = 1.0 - owp
            score = my_wp + self.prior_weight * math.log(max(pr, 1e-6))
            if score > best_score:
                best_score = score
                best_mv = mv
                best_wp = my_wp

        return best_mv, {
            "mode": "1ply",
            "loops": loops_used,
            "candidates": len(cand_moves),
            "win_prob": round(best_wp, 4),
            "uncertainty": round(root_unc, 4),
        }


def _load_model(ckpt_path: str | Path, device: torch.device):
    ckpt = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
    cfg = LoopedChessformerConfig(**ckpt["model_config"])
    model = build_model(cfg).to(device)
    sd = ckpt.get("ema_state_dict") or ckpt.get("model_state_dict") or ckpt
    clean_sd = {(k[10:] if k.startswith("_orig_mod.") else k): v for k, v in sd.items()}
    model.load_state_dict(clean_sd, strict=True)
    model.eval()
    return model, cfg


def _elo_diff(score: float) -> float:
    s = max(0.005, min(0.995, score))
    return -400.0 * math.log10((1.0 / s) - 1.0)


def _open_opponent(args: argparse.Namespace) -> tuple[chess.engine.SimpleEngine, str, int]:
    if args.opponent == "stockfish":
        if not args.stockfish:
            raise ValueError("--stockfish path is required when --opponent stockfish")
        sf_path = Path(args.stockfish)
        eng = chess.engine.SimpleEngine.popen_uci(str(sf_path))
        eng.configure({"UCI_LimitStrength": True, "UCI_Elo": int(args.elo), "Threads": 1})
        return eng, f"Stockfish19_Elo{args.elo}", int(args.elo)

    cmd = [
        sys.executable,
        "-m",
        "maia3.uci",
        "--model",
        args.maia_model,
        "--use-uci-history",
        "--elo",
        str(args.maia_elo),
        "--temperature",
        "0.0",
    ]
    eng = chess.engine.SimpleEngine.popen_uci(cmd)
    return eng, f"Maia3_{args.maia_model}_Elo{args.maia_elo}", int(args.maia_elo)


def main() -> None:
    p = argparse.ArgumentParser(description="Arl-2 0-Ply / 1-Ply Zero-MCTS Evaluator")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--mode", choices=["0ply", "1ply"], default="1ply")
    p.add_argument("--loops", type=int, default=2)
    p.add_argument("--adaptive", action="store_true")
    p.add_argument("--uncertainty-threshold", type=float, default=0.04)
    p.add_argument("--top-k", type=int, default=12)
    p.add_argument("--sanity", action="store_true")
    p.add_argument("--opponent", choices=["stockfish", "maia3"], default="stockfish")
    p.add_argument("--stockfish", type=str, default=None)
    p.add_argument("--elo", type=int, default=2200)
    p.add_argument("--maia-elo", type=int, default=2600)
    p.add_argument("--maia-model", type=str, default="maia3-79m")
    p.add_argument("--no-paired-openings", action="store_true")
    p.add_argument("--games", type=int, default=10)
    p.add_argument("--sf-time", type=float, default=0.1)
    p.add_argument("--out", type=str, default=None)
    p.add_argument("--device", type=str, default=None)
    args = p.parse_args()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, cfg = _load_model(args.checkpoint, device)
    player = Arl2Player(
        model,
        device=device,
        mode=args.mode,
        num_loops=args.loops,
        adaptive=args.adaptive,
        uncertainty_threshold=args.uncertainty_threshold,
        top_k=args.top_k,
    )
    print(f"[EvalV2] Loaded {cfg.name} ({model.count_parameters()/1e6:.2f}M) | mode={args.mode} | loops={args.loops} | adaptive={args.adaptive}", flush=True)

    should_run_match = (args.opponent == "maia3" and not args.sanity) or (args.opponent == "stockfish" and bool(args.stockfish))
    if args.sanity or not should_run_match:
        for label, fen in [
            ("Startpos", chess.STARTING_FEN),
            ("After 1.e4", "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1"),
            ("Mate-in-1", "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4"),
        ]:
            b = chess.Board(fen)
            t0 = time.monotonic()
            mv, info = player.select_move(b)
            dt = (time.monotonic() - t0) * 1000.0
            print(f"  {label:12s} -> {b.san(mv):6s} ({mv.uci()}) | {dt:.1f}ms | {info}", flush=True)
        if not should_run_match:
            return

    paired_openings = not args.no_paired_openings
    wins = draws = losses = 0
    total_arl_moves = 0
    total_arl_ms = 0.0
    total_arl_loops = 0
    total_arl_loop_moves = 0
    pgn_games = []

    opp_eng, opp_name, opp_elo = _open_opponent(args)
    try:
        for g in range(args.games):
            arl_white = (g % 2) == 0
            b = chess.Board()
            game = chess.pgn.Game()
            game.headers["Event"] = f"Arl-2 {args.mode} vs {opp_name}"
            game.headers["White"] = cfg.name if arl_white else opp_name
            game.headers["Black"] = opp_name if arl_white else cfg.name
            node = game
            if paired_openings:
                op_name, op_moves = OPENING_SUITE[(g // 2) % len(OPENING_SUITE)]
                game.headers["Opening"] = op_name
                for uci in op_moves:
                    mv_op = chess.Move.from_uci(uci)
                    node = node.add_variation(mv_op)
                    b.push(mv_op)
            while not b.is_game_over(claim_draw=True) and b.fullmove_number <= 150:
                if b.turn == (chess.WHITE if arl_white else chess.BLACK):
                    t0 = time.monotonic()
                    mv, info = player.select_move(b)
                    dt_ms = (time.monotonic() - t0) * 1000.0
                    total_arl_moves += 1
                    total_arl_ms += dt_ms
                    loops_i = int(info.get("loops", 0))
                    if loops_i > 0:
                        total_arl_loops += loops_i
                        total_arl_loop_moves += 1
                else:
                    mv = opp_eng.play(b, chess.engine.Limit(time=args.sf_time)).move
                node = node.add_variation(mv)
                b.push(mv)
            res = b.result(claim_draw=True)
            game.headers["Result"] = res
            pgn_games.append(game)
            if (res == "1-0" and arl_white) or (res == "0-1" and not arl_white):
                wins += 1
            elif res == "1/2-1/2":
                draws += 1
            else:
                losses += 1
            op_tag = f" [{game.headers.get('Opening', 'Start')}]" if paired_openings else ""
            print(f"  Game {g+1}/{args.games}{op_tag}: {res} (W={wins}/D={draws}/L={losses})", flush=True)
    finally:
        opp_eng.quit()

    score = (wins + 0.5 * draws) / max(1, args.games)
    diff = _elo_diff(score)
    summary = {
        "model": cfg.name,
        "checkpoint": args.checkpoint,
        "mode": args.mode,
        "loops": args.loops,
        "adaptive": args.adaptive,
        "paired_openings": paired_openings,
        "opponent": opp_name,
        "opponent_elo": opp_elo,
        "games": args.games,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "score_pct": round(score * 100.0, 2),
        "est_elo_diff": round(diff, 1),
        "est_elo": round(opp_elo + diff, 1),
        "avg_ms_per_move": round(total_arl_ms / max(1, total_arl_moves), 2),
        "avg_loops": round(total_arl_loops / max(1, total_arl_loop_moves), 2),
    }
    print(f"[Result] {summary}", flush=True)
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        pgn_p = out_p.with_suffix(".pgn")
        with pgn_p.open("w", encoding="utf-8") as f:
            for gm in pgn_games:
                print(gm, file=f)
                print("", file=f)


if __name__ == "__main__":
    main()
