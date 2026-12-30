"""Official paired match evaluator for Arl-2 Hybrid Rust MCTS v2 vs Stockfish 19.

PayTrizz Research (https://paytrizz.com)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import chess
import chess.engine
import chess.pgn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from arl_chess2.search import Arl2GPUEvaluator, Arl2HybridMCTS, MCTS2Config  # noqa: E402

OPENING_SUITE: list[tuple[str, list[str]]] = [
    ("Italian", ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4"]),
    ("Sicilian", ["e2e4", "c7c5", "g1f3", "d7d6", "d2d4"]),
    ("QGD", ["d2d4", "d7d5", "c2c4", "e7e6"]),
    ("CaroKann", ["e2e4", "c7c6", "d2d4", "d7d5"]),
    ("English", ["c2c4", "e7e5", "b1c3", "g8f6"]),
]


def _elo_diff(score: float) -> float:
    if score <= 0.0:
        return -400.0
    if score >= 1.0:
        return 400.0
    return -400.0 * math.log10(1.0 / score - 1.0)


def main() -> None:
    p = argparse.ArgumentParser(description="Arl-2 Hybrid MCTS v2 vs Stockfish 19 Paired Benchmark")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--stockfish", type=str, required=True)
    p.add_argument("--elo", type=int, default=2800)
    p.add_argument("--games", type=int, default=10)
    p.add_argument("--time-ms", type=float, default=600.0)
    p.add_argument("--max-time-ms", type=float, default=950.0)
    p.add_argument("--simulations", type=int, default=3200)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--mlh-weight", type=float, default=0.015)
    p.add_argument("--cuda-graph", action="store_true")
    p.add_argument("--no-cuda-graph", action="store_true")
    p.add_argument("--syzygy-path", type=str, default=None)
    p.add_argument("--sf-time", type=float, default=0.25)
    p.add_argument("--root-loops", type=int, default=4)
    p.add_argument("--leaf-loops", type=int, default=2)
    p.add_argument("--policy-temp", type=float, default=1.35)
    p.add_argument("--uncertainty-beta", type=float, default=2.0)
    p.add_argument("--out", type=str, default=None)
    args = p.parse_args()

    use_cg = not args.no_cuda_graph
    ev = Arl2GPUEvaluator(
        args.checkpoint,
        root_loops=args.root_loops,
        leaf_loops=args.leaf_loops,
        use_compile=False,
        use_cuda_graph=use_cg,
        graph_batch_size=args.batch_size,
    )
    mcts = Arl2HybridMCTS(
        ev,
        MCTS2Config(
            simulations=args.simulations,
            batch_size=args.batch_size,
            policy_temp=args.policy_temp,
            uncertainty_beta=args.uncertainty_beta,
            mlh_weight=args.mlh_weight,
            reuse_tree=True,
            smart_pruning=True,
            mate_solver_nodes=4000,
            syzygy_path=args.syzygy_path,
        ),
    )

    # Warmup GPU once
    mcts.search(chess.Board(), simulations=64)
    mcts.clear_tree()
    mcts.clear_cache()

    sf = chess.engine.SimpleEngine.popen_uci(args.stockfish)
    sf.configure({"UCI_LimitStrength": True, "UCI_Elo": int(args.elo), "Threads": 1})

    wins = draws = losses = 0
    total_ms = 0.0
    total_moves = 0
    total_reused = 0
    total_sims = 0
    pgn_games = []

    print(
        f"[MCTS-v2.2 Bench] {Path(args.checkpoint).name} (CUDA-Graph={use_cg}, B={args.batch_size}, MLH={args.mlh_weight}, "
        f"Syzygy={mcts._tb is not None}, K_root={args.root_loops}/K_leaf={args.leaf_loops}, {args.time_ms:.0f}ms) "
        f"vs Stockfish 19 Elo {args.elo} ({args.sf_time:.2f}s/move) | {args.games} games",
        flush=True,
    )
    try:
        for g in range(args.games):
            arl_white = (g % 2) == 0
            op_name, op_moves = OPENING_SUITE[(g // 2) % len(OPENING_SUITE)]
            mcts.clear_tree()
            mcts.clear_cache()
            board = chess.Board()
            game = chess.pgn.Game()
            game.headers["Event"] = f"Arl-2 v2.1 Hybrid MCTS v2 vs SF19 {args.elo}"
            game.headers["Opening"] = op_name
            game.headers["White"] = "Arl-2 Pro v2.1" if arl_white else f"Stockfish19_{args.elo}"
            game.headers["Black"] = f"Stockfish19_{args.elo}" if arl_white else "Arl-2 Pro v2.1"
            node = game
            for u in op_moves:
                mv_op = chess.Move.from_uci(u)
                node = node.add_variation(mv_op)
                board.push(mv_op)

            t_g = time.monotonic()
            while not board.is_game_over(claim_draw=True) and board.fullmove_number <= 150:
                if (board.turn == chess.WHITE) == arl_white:
                    sr = mcts.search(
                        board,
                        simulations=args.simulations,
                        time_budget_ms=args.time_ms,
                        max_time_ms=args.max_time_ms,
                    )
                    mv = sr.best_move
                    assert mv is not None, f"Null move on {board.fen()}"
                    total_ms += sr.elapsed_ms
                    total_moves += 1
                    total_reused += sr.reused_visits
                    total_sims += sr.simulations
                else:
                    mv = sf.play(board, chess.engine.Limit(time=args.sf_time)).move
                node = node.add_variation(mv)
                board.push(mv)

            res = board.result(claim_draw=True)
            if res == "*":
                res = "1/2-1/2"
            game.headers["Result"] = res
            pgn_games.append(game)
            if (res == "1-0" and arl_white) or (res == "0-1" and not arl_white):
                wins += 1
                tag = "W"
            elif res == "1/2-1/2":
                draws += 1
                tag = "D"
            else:
                losses += 1
                tag = "L"
            side = "W" if arl_white else "B"
            print(
                f"  Game {g+1:2d}/{args.games} | {op_name:9s} ({side}) -> {res:7s} [{tag}] | "
                f"ply={board.ply():3d} | {time.monotonic()-t_g:.1f}s (W={wins}/D={draws}/L={losses})",
                flush=True,
            )
    finally:
        sf.quit()
        mcts.close()

    score = (wins + 0.5 * draws) / max(1, args.games)
    diff = _elo_diff(score)
    summary = {
        "checkpoint": args.checkpoint,
        "opponent": f"Stockfish19_Elo{args.elo}",
        "opponent_elo": int(args.elo),
        "games": int(args.games),
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "score_pct": round(score * 100.0, 2),
        "est_elo_diff": round(diff, 1),
        "est_elo": round(args.elo + diff, 1),
        "avg_ms_per_move": round(total_ms / max(1, total_moves), 1),
        "avg_total_sims": round(total_sims / max(1, total_moves), 1),
        "avg_reused_visits": round(total_reused / max(1, total_moves), 1),
    }
    print(f"[RESULT] {summary}", flush=True)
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
