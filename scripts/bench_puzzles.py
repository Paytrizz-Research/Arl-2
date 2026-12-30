"""Zero-search tactical puzzle benchmark for Arl-2 Looped Chessformer.

Measures how latent loop depth (K = 1, 2, 4, 6, and Adaptive Uncertainty-Gated)
scales full puzzle accuracy (%) and first-move Top-1 accuracy (%) with ZERO tree search.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import chess
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from arl_chess2.encoding import board_to_tensor_24ch, decode_move, legal_move_mask  # noqa: E402
from arl_chess2.models import LoopedChessformerConfig, build_model  # noqa: E402


def _gives_mate(board: chess.Board, mv: chess.Move) -> bool:
    if mv not in board.legal_moves:
        return False
    board.push(mv)
    is_m = board.is_checkmate()
    board.pop()
    return is_m


def load_arl2_checkpoint(ckpt_path: str | Path, device: torch.device):
    ckpt = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
    cfg = LoopedChessformerConfig(**ckpt["model_config"])
    model = build_model(cfg).to(device)
    sd = ckpt.get("ema_state_dict") or ckpt.get("model_state_dict") or ckpt
    clean_sd = {(k[10:] if k.startswith("_orig_mod.") else k): v for k, v in sd.items()}
    model.load_state_dict(clean_sd, strict=True)
    model.eval()
    return model, cfg


@torch.no_grad()
def evaluate_puzzles(
    model,
    puzzles: list[dict[str, Any]],
    *,
    device: torch.device,
    num_loops: int | None = 2,
    adaptive: bool = False,
    k_min: int = 2,
    k_max: int = 6,
    uncertainty_threshold: float = 0.08,
) -> dict[str, Any]:
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    solved = 0
    first_ok = 0
    total = 0
    total_loops = 0
    t0 = time.monotonic()

    for row in puzzles:
        fen = str(row.get("FEN") or "").strip()
        moves_uci = str(row.get("Moves") or "").strip().split()
        if not fen or len(moves_uci) < 2:
            continue
        try:
            board = chess.Board(fen)
            blunder = chess.Move.from_uci(moves_uci[0])
            if blunder not in board.legal_moves:
                continue
            board.push(blunder)
        except ValueError:
            continue

        total += 1
        all_correct = True
        for i in range(1, len(moves_uci)):
            mv_true = chess.Move.from_uci(moves_uci[i])
            if mv_true not in board.legal_moves:
                all_correct = False
                break
            if (i % 2) == 1:
                x = torch.from_numpy(board_to_tensor_24ch(board)).unsqueeze(0).to(device)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    if adaptive:
                        out = model.forward_adaptive(
                            x,
                            k_min=k_min,
                            k_max=k_max,
                            uncertainty_threshold=uncertainty_threshold,
                            compute_aux=False,
                        )
                    else:
                        out = model(x, num_loops=num_loops, compute_aux=False)
                total_loops += int(out["loops_used"][0].item())
                logits = out["policy_logits"][0].float().cpu().numpy()
                mask = legal_move_mask(board)
                logits[~mask] = -1e9
                pred_idx = int(np.argmax(logits))
                mv_pred = decode_move(pred_idx, board.turn, board)

                ok = (mv_pred == mv_true) or _gives_mate(board, mv_pred)
                if i == 1 and ok:
                    first_ok += 1
                if not ok:
                    all_correct = False
                    break
            board.push(mv_true)

        if all_correct:
            solved += 1

    elapsed_ms = (time.monotonic() - t0) * 1000.0
    n = max(1, total)
    return {
        "mode": f"adaptive_{k_min}_{k_max}" if adaptive else f"loops_{num_loops}",
        "puzzles": total,
        "solved_pct": round(100.0 * solved / n, 2),
        "first_move_pct": round(100.0 * first_ok / n, 2),
        "avg_loops": round(total_loops / max(1, total), 2),
        "ms_per_puzzle": round(elapsed_ms / n, 2),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Arl-2 0-Search Puzzle Scaling Benchmark")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--puzzles", type=str, required=True, help="Path to held-out eval_puzzles.jsonl")
    p.add_argument("--limit", type=int, default=1000)
    p.add_argument("--loops", type=str, default="1,2,4,6")
    p.add_argument("--adaptive", action="store_true")
    p.add_argument("--uncertainty-threshold", type=float, default=0.04)
    p.add_argument("--out", type=str, default=None)
    p.add_argument("--device", type=str, default=None)
    args = p.parse_args()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, cfg = load_arl2_checkpoint(args.checkpoint, device)
    print(f"[PuzzleBench] Loaded {cfg.name} ({model.count_parameters()/1e6:.2f}M) on {device}", flush=True)

    rows = []
    with Path(args.puzzles).open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rows.append(json.loads(line))
            if len(rows) >= args.limit:
                break

    results = []
    for k_str in args.loops.split(","):
        k = int(k_str.strip())
        res = evaluate_puzzles(model, rows, device=device, num_loops=k, adaptive=False)
        print(
            f"  K={k}: solved={res['solved_pct']:.2f}% | first_move={res['first_move_pct']:.2f}% | "
            f"{res['ms_per_puzzle']:.1f} ms/puzzle",
            flush=True,
        )
        results.append(res)

    if args.adaptive:
        res_ad = evaluate_puzzles(
            model,
            rows,
            device=device,
            adaptive=True,
            k_min=2,
            k_max=6,
            uncertainty_threshold=args.uncertainty_threshold,
        )
        print(
            f"  Adaptive (2->6): solved={res_ad['solved_pct']:.2f}% | first_move={res_ad['first_move_pct']:.2f}% | "
            f"avg_loops={res_ad['avg_loops']} | {res_ad['ms_per_puzzle']:.1f} ms/puzzle",
            flush=True,
        )
        results.append(res_ad)

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps({"checkpoint": args.checkpoint, "results": results}, indent=2), encoding="utf-8")
        print(f"[PuzzleBench] Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
