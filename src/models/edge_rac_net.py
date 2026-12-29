"""
EdgeFitCountNet v2: RK3588-Friendly Skeleton RAC Network with Lightweight Skeleton-TSM.

Upgrades in v2:
1. Fixed 128-frame subsampled window (covers ~8.5s = 2~5 full cycles even for slow pull-ups).
2. Lightweight Skeleton Temporal Self-Similarity Matrix (Skeleton-TSM) branch:
   Computes cosine similarity matrix (B, 1, T, T) + 2D Conv encoder (100% RKNN native ops)
   to explicitly expose repeating cycle diagonals, fused into the frame-wise density head.
3. Dedicated PAMS projection head so PAMS-TCC shapes tempo-invariant representations
   without conflicting with density regression.
4. Still < 0.55M deployable params (~0.55 MB INT8 on RK3588!).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConfidenceGatedStem(nn.Module):
    def __init__(self, in_channels: int = 7, hidden_dim: int = 128):
        super().__init__()
        self.feat_proj = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, kernel_size=(1, 1), bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
        )
        self.gate_proj = nn.Sequential(
            nn.Conv2d(1, hidden_dim, kernel_size=(3, 1), padding=(1, 0), bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        conf = x[:, -1:, :, :]
        return self.feat_proj(x) * self.gate_proj(conf)


class SpatialJointMix(nn.Module):
    def __init__(self, channels: int, num_joints: int = 17):
        super().__init__()
        self.spatial_conv = nn.Conv2d(
            channels, channels, kernel_size=(1, num_joints), groups=channels, bias=False
        )
        self.pointwise = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=(1, 1), bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pointwise(self.spatial_conv(x))


class MultiScaleDilatedTCNBlock(nn.Module):
    def __init__(self, channels: int, dilations=(1, 2, 4, 8), dropout: float = 0.15):
        super().__init__()
        branch_ch = channels // len(dilations)
        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(
                    channels, branch_ch,
                    kernel_size=(3, 1), padding=(d, 0), dilation=(d, 1), bias=False,
                ),
                nn.BatchNorm2d(branch_ch),
                nn.ReLU(inplace=True),
            )
            for d in dilations
        ])
        self.fuse = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=(1, 1), bias=False),
            nn.BatchNorm2d(channels),
        )
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.cat([b(x) for b in self.branches], dim=1)
        return self.act(x + self.drop(self.fuse(out)))


class LightweightSkeletonTSM(nn.Module):
    """
    RK3588-Friendly Temporal Self-Similarity Matrix (TSM) Encoder.
    Computes (B, 1, T, T) cosine similarity of skeleton embeddings and extracts
    explicit periodicity cues via lightweight 2D convolutions.
    """

    def __init__(self, in_dim: int = 128, out_dim: int = 64):
        super().__init__()
        self.sim_proj = nn.Conv2d(in_dim, 64, kernel_size=(1, 1), bias=False)
        self.tsm_conv = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=2, dilation=2, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, out_dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, emb: torch.Tensor) -> torch.Tensor:
        # emb: (B, C, T, 1)
        z = F.normalize(self.sim_proj(emb).squeeze(-1), dim=1)  # (B, 64, T)
        sim = torch.bmm(z.transpose(1, 2), z).unsqueeze(1)      # (B, 1, T, T)
        feat2d = self.tsm_conv(sim)                             # (B, out_dim, T, T)
        # Pool along reference time axis -> per-frame periodicity descriptor (B, out_dim, T, 1)
        feat_mean = feat2d.mean(dim=-1, keepdim=True)
        feat_max = feat2d.amax(dim=-1, keepdim=True)
        return 0.5 * (feat_mean + feat_max)


class LightweightExemplarMatcher(nn.Module):
    def __init__(self, emb_dim: int = 128):
        super().__init__()
        self.q_proj = nn.Conv2d(emb_dim, emb_dim, kernel_size=(1, 1), bias=False)
        self.k_proj = nn.Conv2d(emb_dim, emb_dim, kernel_size=(1, 1), bias=False)
        self.score_head = nn.Sequential(
            nn.Conv2d(2, 16, kernel_size=(5, 1), padding=(2, 0), bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 1, kernel_size=(1, 1)),
            nn.Sigmoid(),
        )

    def forward(self, query_emb: torch.Tensor, exemplar_emb: torch.Tensor) -> torch.Tensor:
        q = F.normalize(self.q_proj(query_emb).squeeze(-1), dim=1)
        k = F.normalize(self.k_proj(exemplar_emb).squeeze(-1), dim=1)
        sim = torch.bmm(q.transpose(1, 2), k)
        max_sim, _ = sim.max(dim=-1, keepdim=True)
        mean_sim = sim.mean(dim=-1, keepdim=True)
        stats = torch.cat([max_sim, mean_sim], dim=-1).transpose(1, 2).unsqueeze(-1)
        return self.score_head(stats).squeeze(1).squeeze(-1)


class EdgeFitCountNet(nn.Module):
    def __init__(
        self,
        in_channels: int = 7,
        num_joints: int = 17,
        hidden_dim: int = 128,
        num_blocks: int = 4,
        tsm_dim: int = 64,
        use_tsm: bool = True,
        distill_dim: int = 256,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.use_tsm = use_tsm
        self.stem = ConfidenceGatedStem(in_channels, hidden_dim)
        self.spatial_mix = SpatialJointMix(hidden_dim, num_joints)
        self.tcn_blocks = nn.Sequential(*[
            MultiScaleDilatedTCNBlock(hidden_dim, dilations=(1, 2, 4, 8), dropout=dropout)
            for _ in range(num_blocks)
        ])

        self.tsm_encoder = LightweightSkeletonTSM(hidden_dim, tsm_dim) if use_tsm else None
        head_in = hidden_dim + (tsm_dim if use_tsm else 0)

        self.density_head = nn.Sequential(
            nn.Conv2d(head_in, hidden_dim // 2, kernel_size=(3, 1), padding=(1, 0), bias=False),
            nn.BatchNorm2d(hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim // 2, 1, kernel_size=(1, 1)),
            nn.Softplus(),  # Smooth non-negative density, avoids dead ReLU zeros
        )

        # Dedicated PAMS projection head (TRAINING ONLY, decoupled from density head)
        self.pams_proj = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=(1, 1), bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=(1, 1)),
        )

        self.exemplar_matcher = LightweightExemplarMatcher(hidden_dim)
        self.distill_projector = nn.Conv2d(hidden_dim, distill_dim, kernel_size=(1, 1))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        h = self.spatial_mix(h)
        h = self.tcn_blocks(h)
        return h

    def forward(
        self,
        x: torch.Tensor,
        exemplar_x: torch.Tensor = None,
        return_distill: bool = False,
    ) -> dict:
        emb = self.encode(x)  # (B, C, T, 1)
        if self.use_tsm:
            tsm_feat = self.tsm_encoder(emb)
            fused = torch.cat([emb, tsm_feat], dim=1)
        else:
            fused = emb

        density = self.density_head(fused).squeeze(1).squeeze(-1)  # (B, T)
        count = density.sum(dim=-1)
        pams_emb = self.pams_proj(emb).squeeze(-1)

        out = {
            "density": density,
            "count": count,
            "emb": pams_emb,
        }

        if exemplar_x is not None:
            ex_emb = self.encode(exemplar_x)
            compliance = self.exemplar_matcher(emb, ex_emb)
            out["compliance"] = compliance
            out["valid_density"] = density * compliance
            out["valid_count"] = out["valid_density"].sum(dim=-1)

        if return_distill:
            out["distill_feat"] = self.distill_projector(emb).squeeze(-1)

        return out
