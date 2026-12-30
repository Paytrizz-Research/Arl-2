"""Material-aware WDL, HL-Gauss 64-bin targets, and Multi-PV soft policy weighting."""

from __future__ import annotations

import math
import re

import chess
import torch

HL_GAUSS_BINS = 64
_EVAL_MATE_RE = re.compile(r"^#([+-]?\d+)$")


def parse_eval_comment(eval_str: str) -> tuple[float | None, int | None]:
    """Parse a Lichess [%eval ...] value (White perspective) into (cp_white, mate_white)."""
    s = eval_str.strip()
    if not s:
        return None, None
    m = _EVAL_MATE_RE.match(s)
    if m:
        return None, int(m.group(1))
    try:
        pawns = float(s)
    except ValueError:
        return None, None
    return pawns * 100.0, None


def compute_board_material(board: chess.Board) -> int:
    """Compute total non-king material (p=1, n=3, b=3, r=5, q=9), clamped to [17, 78]."""
    material = (
        len(board.pieces(chess.PAWN, chess.WHITE))
        + len(board.pieces(chess.PAWN, chess.BLACK))
        + 3 * (
            len(board.pieces(chess.KNIGHT, chess.WHITE))
            + len(board.pieces(chess.KNIGHT, chess.BLACK))
            + len(board.pieces(chess.BISHOP, chess.WHITE))
            + len(board.pieces(chess.BISHOP, chess.BLACK))
        )
        + 5 * (
            len(board.pieces(chess.ROOK, chess.WHITE))
            + len(board.pieces(chess.ROOK, chess.BLACK))
        )
        + 9 * (
            len(board.pieces(chess.QUEEN, chess.WHITE))
            + len(board.pieces(chess.QUEEN, chess.BLACK))
        )
    )
    return max(17, min(78, material))


def _sigmoid(x: float) -> float:
    if x >= 40.0:
        return 1.0
    if x <= -40.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


def eval_to_wdl(
    cp_stm: float | None,
    mate_stm: int | None,
    material: int = 58,
) -> tuple[float, float, float]:
    """Convert side-to-move evaluation to normalized (W, D, L) probabilities."""
    if mate_stm is not None:
        if mate_stm > 0:
            return (1.0, 0.0, 0.0)
        return (0.0, 0.0, 1.0)
    if cp_stm is None:
        return (0.0, 1.0, 0.0)

    m = max(17, min(78, int(material)))
    t = (m - 17.0) / 61.0
    a_cp = 85.0 + 30.0 * t
    b_cp = 45.0 + 20.0 * t

    w = _sigmoid((cp_stm - a_cp) / b_cp)
    l = _sigmoid((-cp_stm - a_cp) / b_cp)
    d = max(0.0, 1.0 - w - l)
    total = w + d + l
    if total <= 0.0:
        return (0.0, 1.0, 0.0)
    return (w / total, d / total, l / total)


def blend_wdl(
    sf_wdl: tuple[float, float, float],
    outcome_stm: int,
    sf_weight: float = 0.75,
) -> tuple[float, float, float]:
    """Blend Stockfish WDL with actual game outcome from side-to-move perspective."""
    if outcome_stm > 0:
        out = (1.0, 0.0, 0.0)
    elif outcome_stm < 0:
        out = (0.0, 0.0, 1.0)
    else:
        out = (0.0, 1.0, 0.0)
    ow = 1.0 - sf_weight
    w = sf_weight * sf_wdl[0] + ow * out[0]
    d = sf_weight * sf_wdl[1] + ow * out[1]
    l = sf_weight * sf_wdl[2] + ow * out[2]
    total = w + d + l
    return (w / total, d / total, l / total)


def cp_to_winprob_target(cp_stm: float) -> float:
    """Smooth win-probability target in [0, 1] from side-to-move centipawns."""
    return 0.5 * (math.tanh(float(cp_stm) / 400.0) + 1.0)


def compute_multipv_probs(cps_stm: list[float], tau: float = 80.0) -> tuple[int, int, int]:
    """Convert 1..3 Multi-PV centipawn scores into uint8 weights (p1, p2, p3) summing to 255."""
    n = min(3, len(cps_stm))
    if n <= 0:
        return (255, 0, 0)
    if n == 1:
        return (255, 0, 0)

    vals = [float(x) for x in cps_stm[:n]]
    best = max(vals)
    t = max(10.0, float(tau))
    exps = [math.exp(max(-40.0, (v - best) / t)) for v in vals]
    s = sum(exps)
    probs = [e / s for e in exps]

    # Largest-remainder quantization to exact sum 255
    scaled = [p * 255.0 for p in probs]
    ints = [int(math.floor(x)) for x in scaled]
    rem = 255 - sum(ints)
    order = sorted(range(n), key=lambda i: scaled[i] - ints[i], reverse=True)
    for k in range(rem):
        ints[order[k]] += 1

    while len(ints) < 3:
        ints.append(0)
    return (int(ints[0]), int(ints[1]), int(ints[2]))


def hl_gauss_bin_centers(
    num_bins: int = HL_GAUSS_BINS,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Return bin center coordinates on [0, 1] of shape (num_bins,)."""
    step = 1.0 / float(num_bins)
    return torch.linspace(0.5 * step, 1.0 - 0.5 * step, num_bins, device=device, dtype=dtype)


def hl_gauss_targets(
    y: torch.Tensor,
    num_bins: int = HL_GAUSS_BINS,
    sigma: float = 0.04,
) -> torch.Tensor:
    """Compute exact HL-Gauss target probability distributions over [0, 1].

    Args:
        y: Tensor of scalar win-probability targets in [0, 1] with shape (B,).
        num_bins: Number of histogram bins (default 64).
        sigma: Gaussian smoothing standard deviation (default 0.04).

    Returns:
        Probability tensor of shape (B, num_bins) summing to 1.0 along dim=-1.
    """
    y_clamped = y.to(dtype=torch.float32).clamp(0.0, 1.0).unsqueeze(-1)
    edges = torch.linspace(0.0, 1.0, num_bins + 1, device=y.device, dtype=torch.float32)
    denom = float(sigma) * math.sqrt(2.0)
    cdf = 0.5 * (1.0 + torch.erf((edges.unsqueeze(0) - y_clamped) / denom))
    probs = (cdf[:, 1:] - cdf[:, :-1]).clamp_min(0.0)
    return probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)
