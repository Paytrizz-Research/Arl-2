"""Arl-2: Adaptive Latent-Depth Looped Chessformer (PayTrizz Research).

Architecture combines:
  1. Canonical 24-channel tactical square tokens (zero ResNet/CNN).
  2. Prelude (n_prelude) -> Weight-tied Tactical Core (n_core, looped K times with
     anchored input residual + learned step embedding) -> Coda (n_coda).
  3. Pre-Norm RMSNorm, QK-Norm, SwiGLU (d_ff = 2 * d_model), 2D Relative Position Bias,
     and shared Compact SmolGen / Geometric Attention Bias (GAB).
  4. Zero-initialized residual output projections for stable deep-loop training.
  5. Six multi-task heads:
     - Source-Destination Attention Policy Head (1,858 moves + 66 underpromotions)
     - Auxiliary Opponent-Reply Head (1,858 moves, skippable at inference for 0 ms cost)
     - Square-Preserving WDL Value Head (3 classes, no mean pooling)
     - HL-Gauss 64-Bin Distributional Value Head (returns logits + expected win_prob)
     - Value-Error / Uncertainty Head (drives Adaptive Latent Loops & Rust MCTS v2)
     - Moves-Left Head (1 scalar, Softplus)
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..encoding.board import INPUT_CHANNELS
from ..encoding.moves import (
    MOVE_FROM_SQUARES,
    MOVE_TO_SQUARES,
    NUM_MOVES,
    UNDERPROMO_FILE_INDICES,
    UNDERPROMO_MOVE_INDICES,
    UNDERPROMO_TYPE_INDICES,
)
from ..encoding.wdl import HL_GAUSS_BINS, hl_gauss_bin_centers


@dataclass
class LoopedChessformerConfig:
    name: str = "arl2_pro"
    in_channels: int = INPUT_CHANNELS
    n_prelude: int = 4
    n_core: int = 4
    n_coda: int = 4
    default_loops: int = 2
    max_steps: int = 8
    d_model: int = 512
    n_heads: int = 16
    d_ff: int = 1024
    smolgen_hidden: int = 128
    smolgen_per_sq: int = 16
    smolgen_gen_dim: int = 256
    d_policy: int = 64
    hl_bins: int = HL_GAUSS_BINS
    dropout: float = 0.05


MODEL_PRESETS: dict[str, LoopedChessformerConfig] = {
    "arl2_mini": LoopedChessformerConfig(
        name="arl2_mini",
        n_prelude=2,
        n_core=2,
        n_coda=2,
        default_loops=2,
        d_model=256,
        n_heads=8,
        d_ff=512,
        smolgen_hidden=64,
        smolgen_per_sq=8,
        smolgen_gen_dim=128,
        d_policy=32,
        dropout=0.05,
    ),
    "arl2_base": LoopedChessformerConfig(
        name="arl2_base",
        n_prelude=4,
        n_core=4,
        n_coda=4,
        default_loops=2,
        d_model=384,
        n_heads=12,
        d_ff=768,
        smolgen_hidden=96,
        smolgen_per_sq=12,
        smolgen_gen_dim=192,
        d_policy=48,
        dropout=0.05,
    ),
    "arl2_pro": LoopedChessformerConfig(
        name="arl2_pro",
        n_prelude=4,
        n_core=4,
        n_coda=4,
        default_loops=2,
        d_model=512,
        n_heads=16,
        d_ff=1024,
        smolgen_hidden=128,
        smolgen_per_sq=16,
        smolgen_gen_dim=256,
        d_policy=64,
        dropout=0.05,
    ),
}


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * rms).to(x.dtype) * self.weight


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.w_gate_up = nn.Linear(d_model, d_ff * 2, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        self.drop = nn.Dropout(dropout)
        # Zero-init residual projection for deep looped stability
        nn.init.zeros_(self.w_down.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.drop(self.w_down(F.silu(gate) * up))


class CompactSmolGen(nn.Module):
    """Per-block compression producing dynamic board-dependent (B, H, 64, 64) bias."""

    def __init__(self, d_model: int, n_heads: int, per_sq: int, hidden: int, gen_dim: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.compress = nn.Linear(d_model, per_sq, bias=False)
        self.fc1 = nn.Linear(64 * per_sq, hidden, bias=False)
        self.norm1 = RMSNorm(hidden)
        self.fc2 = nn.Linear(hidden, n_heads * gen_dim, bias=False)
        self.norm2 = RMSNorm(gen_dim)

    def forward(self, x: torch.Tensor, shared_proj: nn.Linear) -> torch.Tensor:
        bsz = x.shape[0]
        c = self.compress(x).reshape(bsz, -1)
        h = F.silu(self.norm1(self.fc1(c)))
        g = self.norm2(self.fc2(h).view(bsz, self.n_heads, -1))
        # (B, H, 4096) -> (B, H, 64, 64)
        return shared_proj(g).view(bsz, self.n_heads, 64, 64)


class ChessformerBlock(nn.Module):
    def __init__(self, cfg: LoopedChessformerConfig) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.d_head = cfg.d_model // cfg.n_heads
        self.norm1 = RMSNorm(cfg.d_model)
        self.qkv = nn.Linear(cfg.d_model, cfg.d_model * 3, bias=False)
        self.q_norm = RMSNorm(self.d_head)
        self.k_norm = RMSNorm(self.d_head)
        self.out_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        nn.init.zeros_(self.out_proj.weight)
        self.attn_drop = cfg.dropout
        self.resid_drop = nn.Dropout(cfg.dropout)

        self.smolgen = CompactSmolGen(
            cfg.d_model, cfg.n_heads, cfg.smolgen_per_sq, cfg.smolgen_hidden, cfg.smolgen_gen_dim
        )
        self.norm2 = RMSNorm(cfg.d_model)
        self.ffn = SwiGLU(cfg.d_model, cfg.d_ff, dropout=cfg.dropout)

    def forward(
        self,
        x: torch.Tensor,
        rel_bias: torch.Tensor,
        shared_smolgen_proj: nn.Linear,
    ) -> torch.Tensor:
        bsz, n_tok, _ = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(bsz, n_tok, 3, self.n_heads, self.d_head)
        q, k, v = qkv.unbind(dim=2)
        q = self.q_norm(q).transpose(1, 2)  # (B, H, 64, d_head)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)

        dyn_bias = self.smolgen(h, shared_smolgen_proj)
        attn_bias = (rel_bias + dyn_bias).to(dtype=q.dtype)
        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_bias,
            dropout_p=self.attn_drop if self.training else 0.0,
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, n_tok, -1)
        x = x + self.resid_drop(self.out_proj(attn_out))
        x = x + self.ffn(self.norm2(x))
        return x


class SourceDestPolicyHead(nn.Module):
    """Canonical 1,858-move Source-Destination attention policy head with underpromotions."""

    def __init__(self, d_model: int, d_policy: int) -> None:
        super().__init__()
        self.scale = 1.0 / math.sqrt(float(d_policy))
        self.q_proj = nn.Linear(d_model, d_policy, bias=False)
        self.k_proj = nn.Linear(d_model, d_policy, bias=False)
        # 3 underpromotion types (N, B, R) applied to destination rank 7 (squares 56..63)
        self.promo_proj = nn.Linear(d_policy, 3, bias=False)

        self.register_buffer("from_sq", torch.from_numpy(MOVE_FROM_SQUARES).long(), persistent=False)
        self.register_buffer("to_sq", torch.from_numpy(MOVE_TO_SQUARES).long(), persistent=False)
        self.register_buffer("up_idx", torch.from_numpy(UNDERPROMO_MOVE_INDICES).long(), persistent=False)
        self.register_buffer("up_file", torch.from_numpy(UNDERPROMO_FILE_INDICES).long(), persistent=False)
        self.register_buffer("up_type", torch.from_numpy(UNDERPROMO_TYPE_INDICES).long(), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q = self.q_proj(x)  # (B, 64, d_p)
        k = self.k_proj(x)  # (B, 64, d_p)
        scores = torch.matmul(q, k.transpose(-1, -2)) * self.scale  # (B, 64, 64)
        logits = scores[:, self.from_sq, self.to_sq]  # (B, 1858)
        promo_offsets = self.promo_proj(k[:, 56:64, :])  # (B, 8, 3)
        logits = logits.clone()
        logits[:, self.up_idx] = logits[:, self.up_idx] + promo_offsets[:, self.up_file, self.up_type]
        return logits


class LoopedChessformer(nn.Module):
    """Adaptive Latent-Depth Looped Chessformer (Arl-2)."""

    def __init__(self, cfg: LoopedChessformerConfig) -> None:
        super().__init__()
        self.cfg = cfg

        # Input stem (24 canonical channels -> d_model)
        self.stem = nn.Linear(cfg.in_channels, cfg.d_model, bias=False)
        self.pos_emb = nn.Parameter(torch.randn(1, 64, cfg.d_model) * 0.02)
        self.stem_norm = RMSNorm(cfg.d_model)
        self.stem_drop = nn.Dropout(cfg.dropout)

        # Learned step embeddings for recurrent iterations
        self.step_emb = nn.Parameter(torch.randn(cfg.max_steps, 1, 1, cfg.d_model) * 0.02)
        self.loop_in_norm = RMSNorm(cfg.d_model)

        # 2D Relative Position Bias (15x15) per head
        self.rel_bias_table = nn.Parameter(torch.zeros(cfg.n_heads, 15 * 15))
        coords = torch.arange(64)
        df = (coords.unsqueeze(1) & 7) - (coords.unsqueeze(0) & 7) + 7
        dr = (coords.unsqueeze(1) >> 3) - (coords.unsqueeze(0) >> 3) + 7
        self.register_buffer("rel_idx", (dr * 15 + df).long(), persistent=False)

        # Single shared SmolGen expansion projection across all blocks
        self.shared_smolgen_proj = nn.Linear(cfg.smolgen_gen_dim, 64 * 64, bias=False)
        nn.init.normal_(self.shared_smolgen_proj.weight, std=0.01)

        # Prelude -> Recurrent Tactical Core -> Coda
        self.prelude = nn.ModuleList([ChessformerBlock(cfg) for _ in range(cfg.n_prelude)])
        self.core = nn.ModuleList([ChessformerBlock(cfg) for _ in range(cfg.n_core)])
        self.coda = nn.ModuleList([ChessformerBlock(cfg) for _ in range(cfg.n_coda)])
        self.final_norm = RMSNorm(cfg.d_model)

        # 6 Multi-task heads
        self.policy_head = SourceDestPolicyHead(cfg.d_model, cfg.d_policy)
        self.reply_head = SourceDestPolicyHead(cfg.d_model, cfg.d_policy)

        # Square-preserving WDL Value head (3 classes)
        self.wdl_proj = nn.Linear(cfg.d_model, 32, bias=False)
        self.wdl_mlp = nn.Sequential(
            nn.Linear(64 * 32, 128),
            nn.SiLU(),
            nn.Linear(128, 3),
        )

        # Square-preserving HL-Gauss 64-bin distributional value head
        self.hl_proj = nn.Linear(cfg.d_model, 32, bias=False)
        self.hl_mlp = nn.Sequential(
            nn.Linear(64 * 32, 256),
            nn.SiLU(),
            nn.Linear(256, cfg.hl_bins),
        )
        self.register_buffer("hl_centers", hl_gauss_bin_centers(cfg.hl_bins), persistent=False)

        # Uncertainty / Value-Error head (guides adaptive latent depth & Rust MCTS v2)
        self.unc_proj = nn.Linear(cfg.d_model, 8, bias=False)
        self.unc_mlp = nn.Sequential(
            nn.Linear(64 * 8, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )

        # Moves-Left head
        self.mlh_proj = nn.Linear(cfg.d_model, 8, bias=False)
        self.mlh_mlp = nn.Sequential(
            nn.Linear(64 * 8, 128),
            nn.SiLU(),
            nn.Linear(128, 1),
        )

    def _rel_bias(self) -> torch.Tensor:
        return self.rel_bias_table[:, self.rel_idx].unsqueeze(0)  # (1, H, 64, 64)

    def _encode_prelude(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Accept (B, 24, 8, 8) or (B, 64, 24)
        if x.dim() == 4:
            x = x.flatten(2).transpose(1, 2)
        e_board = self.stem_drop(self.stem_norm(self.stem(x) + self.pos_emb))
        rel_bias = self._rel_bias()
        h = e_board
        for blk in self.prelude:
            h = blk(h, rel_bias, self.shared_smolgen_proj)
        return h, e_board, rel_bias

    def _run_core_step(
        self,
        h: torch.Tensor,
        e_board: torch.Tensor,
        step_idx: int,
        rel_bias: torch.Tensor,
    ) -> torch.Tensor:
        emb_idx = min(step_idx, self.cfg.max_steps - 1)
        h = self.loop_in_norm(h + e_board + self.step_emb[emb_idx].to(dtype=h.dtype))
        for blk in self.core:
            h = blk(h, rel_bias, self.shared_smolgen_proj)
        return h

    def _decode_coda_and_heads(
        self,
        h: torch.Tensor,
        rel_bias: torch.Tensor,
        *,
        compute_aux: bool = True,
        compute_mlh: bool = False,
    ) -> dict[str, torch.Tensor]:
        for blk in self.coda:
            h = blk(h, rel_bias, self.shared_smolgen_proj)
        z = self.final_norm(h)
        bsz = z.shape[0]

        policy_logits = self.policy_head(z)
        wdl_logits = self.wdl_mlp(F.silu(self.wdl_proj(z)).reshape(bsz, -1))
        hl_logits = self.hl_mlp(F.silu(self.hl_proj(z)).reshape(bsz, -1))
        hl_probs = F.softmax(hl_logits.float(), dim=-1)
        win_prob = (hl_probs * self.hl_centers.to(device=hl_probs.device, dtype=torch.float32)).sum(dim=-1, keepdim=True)
        unc_pred = F.softplus(self.unc_mlp(F.silu(self.unc_proj(z)).reshape(bsz, -1)))

        out: dict[str, torch.Tensor] = {
            "policy_logits": policy_logits,
            "wdl_logits": wdl_logits,
            "hl_value_logits": hl_logits,
            "win_prob": win_prob,
            "uncertainty_pred": unc_pred,
        }
        if compute_aux:
            out["reply_logits"] = self.reply_head(z)
        if compute_aux or compute_mlh:
            out["mlh_pred"] = F.softplus(self.mlh_mlp(F.silu(self.mlh_proj(z)).reshape(bsz, -1)))
        return out

    def forward(
        self,
        x: torch.Tensor,
        *,
        num_loops: int | None = None,
        compute_aux: bool = True,
        compute_mlh: bool = False,
    ) -> dict[str, torch.Tensor]:
        loops = self.cfg.default_loops if num_loops is None else max(1, int(num_loops))
        h, e_board, rel_bias = self._encode_prelude(x)
        for k in range(loops):
            h = self._run_core_step(h, e_board, k, rel_bias)
        out = self._decode_coda_and_heads(h, rel_bias, compute_aux=compute_aux, compute_mlh=compute_mlh)
        out["loops_used"] = torch.full((x.shape[0],), loops, dtype=torch.long, device=x.device)
        return out

    @torch.no_grad()
    def forward_adaptive(
        self,
        x: torch.Tensor,
        *,
        k_min: int = 2,
        k_max: int = 6,
        uncertainty_threshold: float = 0.08,
        compute_aux: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Adaptive latent-depth test-time thinking: extra loops only on sharp positions."""
        h, e_board, rel_bias = self._encode_prelude(x)
        bsz = h.shape[0]
        loops_used = torch.full((bsz,), k_min, dtype=torch.long, device=h.device)

        for k in range(k_min):
            h = self._run_core_step(h, e_board, k, rel_bias)

        out = self._decode_coda_and_heads(h, rel_bias, compute_aux=compute_aux)
        if k_max <= k_min:
            out["loops_used"] = loops_used
            return out

        active = out["uncertainty_pred"].squeeze(-1) > uncertainty_threshold
        for k in range(k_min, k_max):
            if not active.any():
                break
            idx = active.nonzero(as_tuple=False).squeeze(-1)
            h_next = self._run_core_step(h[idx], e_board[idx], k, rel_bias)
            h = h.clone()
            h[idx] = h_next
            loops_used[idx] = k + 1

            sub_out = self._decode_coda_and_heads(h_next, rel_bias, compute_aux=compute_aux)
            for key, val in sub_out.items():
                out[key] = out[key].clone()
                out[key][idx] = val
            active[idx] = sub_out["uncertainty_pred"].squeeze(-1) > uncertainty_threshold

        out["loops_used"] = loops_used
        return out

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


def build_model(preset_or_cfg: str | LoopedChessformerConfig) -> LoopedChessformer:
    if isinstance(preset_or_cfg, str):
        if preset_or_cfg not in MODEL_PRESETS:
            raise ValueError(f"Unknown preset '{preset_or_cfg}'. Choices: {list(MODEL_PRESETS)}")
        cfg = MODEL_PRESETS[preset_or_cfg]
    else:
        cfg = preset_or_cfg
    return LoopedChessformer(cfg)
