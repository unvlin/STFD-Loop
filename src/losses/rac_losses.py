"""Loss functions v2: Metric-aligned Relative MAE + Frame Density Loss + PAMS-TCC."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DensityCountingLoss(nn.Module):
    """Combines frame-wise density MSE/SmoothL1 + direct Relative MAE loss (aligned with RepCount MAE)."""

    def __init__(self, count_weight: float = 1.0, rel_weight: float = 1.0):
        super().__init__()
        self.count_weight = count_weight
        self.rel_weight = rel_weight

    def forward(self, pred_density: torch.Tensor, gt_density: torch.Tensor) -> torch.Tensor:
        # Scale up per-frame density by 10x so gradients are crisp
        density_loss = F.smooth_l1_loss(pred_density * 10.0, gt_density * 10.0)
        pred_count = pred_density.sum(dim=-1)
        gt_count = gt_density.sum(dim=-1)
        abs_loss = F.smooth_l1_loss(pred_count, gt_count)
        rel_mae = (torch.abs(pred_count - gt_count) / (gt_count + 0.5)).mean()
        return density_loss + self.count_weight * abs_loss + self.rel_weight * rel_mae


class PAMSTemporalCycleLoss(nn.Module):
    def __init__(self, temperature: float = 0.1):
        super().__init__()
        self.temperature = temperature

    def forward(self, emb_a: torch.Tensor, emb_b: torch.Tensor) -> torch.Tensor:
        u = F.normalize(emb_a, dim=1).transpose(1, 2)
        v = F.normalize(emb_b, dim=1).transpose(1, 2)
        sim_ab = torch.bmm(u, v.transpose(1, 2)) / self.temperature
        alpha = F.softmax(sim_ab, dim=-1)
        v_tilde = torch.bmm(alpha, v)
        sim_ba = torch.bmm(v_tilde, u.transpose(1, 2)) / self.temperature
        beta = F.softmax(sim_ba, dim=-1)
        B, T_a, _ = u.shape
        t_idx = torch.linspace(0.0, 1.0, T_a, device=u.device).view(1, 1, T_a)
        pred_t = (beta * t_idx).sum(dim=-1)
        target_t = t_idx.squeeze(1).expand(B, T_a)
        return F.mse_loss(pred_t, target_t)


class CrossModalDistillLoss(nn.Module):
    def forward(self, student_feat: torch.Tensor, teacher_feat: torch.Tensor) -> torch.Tensor:
        s = F.normalize(student_feat, dim=1)
        t = F.normalize(teacher_feat.detach(), dim=1)
        return (1.0 - (s * t).sum(dim=1)).mean()
