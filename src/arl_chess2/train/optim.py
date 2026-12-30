"""Muon + AdamW hybrid optimizer and WSD learning rate scheduler for Arl-2."""

from __future__ import annotations

import math

import torch
from torch.optim import AdamW, Optimizer


def _newton_schulz_orthogonalize(grad: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """5-step Newton-Schulz iteration approximating the nearest semi-orthogonal matrix."""
    a, b, c = 3.4445, -4.7750, 2.0315
    x = grad.to(dtype=torch.bfloat16 if grad.is_cuda else torch.float32)
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.T
    x = x / (x.norm() + 1e-7)
    for _ in range(steps):
        mat_a = x @ x.T
        mat_b = b * mat_a + c * (mat_a @ mat_a)
        x = a * x + mat_b @ x
    if transposed:
        x = x.T
    return x.to(dtype=grad.dtype)


class Muon(Optimizer):
    """Minimal Muon optimizer for 2D Transformer hidden weight matrices."""

    def __init__(
        self,
        params,
        lr: float = 0.02,
        momentum: float = 0.95,
        weight_decay: float = 0.01,
        ns_steps: int = 5,
    ) -> None:
        defaults = dict(lr=lr, momentum=momentum, weight_decay=weight_decay, ns_steps=ns_steps)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = group["lr"]
            beta = group["momentum"]
            wd = group["weight_decay"]
            steps = group["ns_steps"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                if g.ndim != 2:
                    continue
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(g)
                buf = state["momentum_buffer"]
                buf.lerp_(g, 1.0 - beta)
                upd = g.lerp(buf, beta)  # Nesterov momentum
                orth = _newton_schulz_orthogonalize(upd, steps=steps)
                # Scale update cleanly by matrix aspect ratio
                scale = max(1.0, p.shape[0] / p.shape[1]) ** 0.5
                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_(orth, alpha=-lr * scale * 0.2)
        return loss


def build_muon_adamw_optimizer(
    model: torch.nn.Module,
    *,
    muon_lr: float = 0.02,
    adam_lr: float = 3e-4,
    weight_decay: float = 0.01,
) -> tuple[Muon, AdamW]:
    """Split model parameters into Muon (2D hidden trunk weights) and AdamW (others)."""
    muon_params = []
    adam_decay = []
    adam_no_decay = []

    skip_keywords = ("stem", "pos_emb", "step_emb", "rel_bias", "head", "wdl_", "hl_", "unc_", "mlh_")
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_hidden_2d = (
            p.ndim == 2
            and any(seg in name for seg in ("prelude.", "core.", "coda.", "shared_smolgen_proj"))
            and not any(kw in name for kw in skip_keywords)
        )
        if is_hidden_2d:
            muon_params.append(p)
        elif p.ndim >= 2:
            adam_decay.append(p)
        else:
            adam_no_decay.append(p)

    muon_opt = Muon(muon_params, lr=muon_lr, weight_decay=weight_decay)
    adam_opt = AdamW(
        [
            {"params": adam_decay, "weight_decay": weight_decay},
            {"params": adam_no_decay, "weight_decay": 0.0},
        ],
        lr=adam_lr,
        betas=(0.9, 0.95),
        eps=1e-8,
    )
    return muon_opt, adam_opt


def get_wsd_lr_multiplier(
    step: int,
    total_steps: int,
    warmup_ratio: float = 0.03,
    decay_ratio: float = 0.15,
    min_ratio: float = 0.02,
) -> float:
    """Warmup-Stable-Decay (WSD) learning rate multiplier."""
    if total_steps <= 1:
        return 1.0
    warmup_steps = max(1, int(total_steps * warmup_ratio))
    decay_steps = max(1, int(total_steps * decay_ratio))
    stable_end = max(warmup_steps, total_steps - decay_steps)

    if step < warmup_steps:
        return max(min_ratio, float(step + 1) / float(warmup_steps))
    if step <= stable_end:
        return 1.0
    t = min(1.0, float(step - stable_end) / float(max(1, total_steps - stable_end)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * t))
    return min_ratio + (1.0 - min_ratio) * cosine
