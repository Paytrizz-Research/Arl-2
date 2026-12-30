"""6-Head Multi-Task Loss for Arl-2 (Multi-PV, Opponent-Reply, WDL, HL-Gauss, Uncertainty, MLH)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..encoding.board import MASKED_CP, MASKED_MLH, MASKED_MOVE
from ..encoding.wdl import HL_GAUSS_BINS, hl_gauss_targets


class Arl2MultiTaskLoss(nn.Module):
    def __init__(
        self,
        *,
        policy_weight: float = 1.0,
        reply_weight: float = 0.25,
        wdl_weight: float = 0.75,
        hl_weight: float = 0.75,
        uncertainty_weight: float = 0.20,
        mlh_weight: float = 0.05,
        hl_bins: int = HL_GAUSS_BINS,
        hl_sigma: float = 0.04,
    ) -> None:
        super().__init__()
        self.policy_weight = policy_weight
        self.reply_weight = reply_weight
        self.wdl_weight = wdl_weight
        self.hl_weight = hl_weight
        self.uncertainty_weight = uncertainty_weight
        self.mlh_weight = mlh_weight
        self.hl_bins = hl_bins
        self.hl_sigma = hl_sigma

    def forward(
        self,
        outputs: dict[str, torch.Tensor],
        targets: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, float]]:
        policy_logits = outputs["policy_logits"].float()
        bsz = policy_logits.shape[0]
        device = policy_logits.device

        # 1) Multi-PV soft cross-entropy over (move1, move2, move3)
        if "legal_mask" in targets and targets["legal_mask"] is not None:
            policy_logits = policy_logits.masked_fill(~targets["legal_mask"], -1e9)
        log_probs = F.log_softmax(policy_logits, dim=-1)

        m1 = targets["move1"].long()
        m2 = targets["move2"].long()
        m3 = targets["move3"].long()
        w1 = targets["p1"].float() / 255.0
        w2 = targets["p2"].float() / 255.0
        w3 = targets["p3"].float() / 255.0

        row_idx = torch.arange(bsz, device=device)
        loss_p = -(w1 * log_probs[row_idx, m1])
        valid2 = m2 != MASKED_MOVE
        if valid2.any():
            loss_p = loss_p - w2 * valid2.float() * log_probs[row_idx, m2.clamp_max(log_probs.shape[-1] - 1)]
        valid3 = m3 != MASKED_MOVE
        if valid3.any():
            loss_p = loss_p - w3 * valid3.float() * log_probs[row_idx, m3.clamp_max(log_probs.shape[-1] - 1)]
        policy_loss = loss_p.mean()

        # Top-1 accuracy (against PV1)
        top1_acc = (policy_logits.argmax(dim=-1) == m1).float().mean()

        # 2) Auxiliary Opponent-Reply cross-entropy (t+1 lookahead)
        reply_loss = torch.zeros((), device=device, dtype=torch.float32)
        if "reply_logits" in outputs and "reply_move" in targets:
            rep_t = targets["reply_move"].long()
            valid_rep = rep_t != MASKED_MOVE
            if valid_rep.any():
                rep_logits = outputs["reply_logits"][valid_rep].float()
                reply_loss = F.cross_entropy(rep_logits, rep_t[valid_rep])

        # 3) WDL soft cross-entropy
        wdl_logits = outputs["wdl_logits"].float()
        wdl_target = targets["wdl"].float()
        wdl_log_probs = F.log_softmax(wdl_logits, dim=-1)
        wdl_loss = -(wdl_target * wdl_log_probs).sum(dim=-1).mean()

        # 4) HL-Gauss 64-bin distributional value CE (masked when cp_i16 == MASKED_CP)
        hl_loss = torch.zeros((), device=device, dtype=torch.float32)
        unc_loss = torch.zeros((), device=device, dtype=torch.float32)
        cp_t = targets["cp_i16"]
        valid_cp = cp_t != MASKED_CP
        if valid_cp.any():
            target_wp = 0.5 * (torch.tanh(cp_t[valid_cp].float() / 400.0) + 1.0)
            gauss_tgt = hl_gauss_targets(target_wp, num_bins=self.hl_bins, sigma=self.hl_sigma)
            hl_log_probs = F.log_softmax(outputs["hl_value_logits"][valid_cp].float(), dim=-1)
            hl_loss = -(gauss_tgt * hl_log_probs).sum(dim=-1).mean()

            # 5) Value-Error / Uncertainty Smooth-L1 loss
            pred_wp = outputs["win_prob"][valid_cp].float().squeeze(-1).detach()
            err_target = (pred_wp - target_wp).abs()
            unc_pred = outputs["uncertainty_pred"][valid_cp].float().squeeze(-1)
            unc_loss = F.smooth_l1_loss(unc_pred, err_target, beta=0.05)

        # 6) Moves-Left Huber loss (masked when moves_left == MASKED_MLH)
        mlh_loss = torch.zeros((), device=device, dtype=torch.float32)
        if "mlh_pred" in outputs and "moves_left" in targets:
            mlh_t = targets["moves_left"]
            valid_mlh = mlh_t != MASKED_MLH
            if valid_mlh.any():
                mlh_loss = F.huber_loss(
                    outputs["mlh_pred"][valid_mlh].float().squeeze(-1),
                    mlh_t[valid_mlh].float(),
                    delta=10.0,
                )

        total = (
            self.policy_weight * policy_loss
            + self.reply_weight * reply_loss
            + self.wdl_weight * wdl_loss
            + self.hl_weight * hl_loss
            + self.uncertainty_weight * unc_loss
            + self.mlh_weight * mlh_loss
        )
        metrics = {
            "loss": float(total.detach().item()),
            "policy_loss": float(policy_loss.detach().item()),
            "reply_loss": float(reply_loss.detach().item()),
            "wdl_loss": float(wdl_loss.detach().item()),
            "hl_loss": float(hl_loss.detach().item()),
            "unc_loss": float(unc_loss.detach().item()),
            "mlh_loss": float(mlh_loss.detach().item()),
            "top1_acc": float(top1_acc.detach().item()),
        }
        return total, metrics
