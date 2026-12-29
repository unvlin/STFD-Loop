"""
STFD-Count & STFD-Loop (Spatio-Temporal Factorized Decoupling + Loop Transformer).
Faithfully implements Equations (3-5) to (3-17) and Loop Transformer (Midterm Sec II.2.1):
  1. Joint Embedding + Positional Encoding: H^0 = W_e X + E_J + E_T
  2. Spatial Transformer Encoder (frame-wise MHSA over V=17 joints)
  3. Learnable Attention Joint Pooling (V -> 1): F in R^(B, T, D)
  4. Temporal Encoder:
     - mode='stfd': Standard L-layer Temporal Transformer Encoder (STFD-Large / STFD-Count)
     - mode='loop': Shared-weight Loop Transformer with Periodic Memory & Confidence Gate
  5. Multi-Scale Motion Compensation: Δ_1, Δ_2, Δ_4 + Gated Fusion Z_t = H^T_t + g_t * M_t
  6. Multi-Head Self-Similarity Matrix (S in R^(B, H_s, T, T)) + 2D Conv Periodicity Decoder
     -> Frame-wise Density Map + Global Periodicity Count
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class AttentionJointPool(nn.Module):
    """Learnable attention pooling over V joints: (B, T, V, D) -> (B, T, D)."""

    def __init__(self, dim: int):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.Tanh(),
            nn.Linear(dim // 2, 1),
        )

    def forward(self, x: torch.Tensor, joint_conf: torch.Tensor = None) -> torch.Tensor:
        # x: (B, T, V, D), joint_conf: (B, T, V, 1)
        logits = self.attn(x)  # (B, T, V, 1)
        if joint_conf is not None:
            logits = logits + torch.log(joint_conf.clamp(min=1e-3))
        weights = F.softmax(logits, dim=2)
        return (x * weights).sum(dim=2)  # (B, T, D)


class MultiScaleMotionCompensation(nn.Module):
    """Equations (3-14) ~ (3-17): Δ_1, Δ_2, Δ_4 multi-scale temporal differences + gated fusion."""

    def __init__(self, dim: int, scales=(1, 2, 4)):
        super().__init__()
        self.scales = scales
        self.motion_proj = nn.Sequential(
            nn.Linear(dim * len(scales), dim),
            nn.LayerNorm(dim),
            nn.GELU(),
        )
        self.gate = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.Sigmoid(),
        )

    def forward(self, f_seq: torch.Tensor, h_temp: torch.Tensor) -> torch.Tensor:
        # f_seq, h_temp: (B, T, D)
        diffs = []
        for k in self.scales:
            shifted = torch.cat([f_seq[:, :k, :], f_seq[:, :-k, :]], dim=1)
            diffs.append(f_seq - shifted)
        m_t = self.motion_proj(torch.cat(diffs, dim=-1))
        g_t = self.gate(torch.cat([h_temp, m_t], dim=-1))
        return h_temp + g_t * m_t


class LoopTemporalEncoder(nn.Module):
    """
    Loop Transformer (Midterm Sec II.2.1):
    Shares temporal Transformer block weights across `num_loops` iterations, maintaining a
    Periodic Memory state updated via a learnable Confidence Gate to iteratively refine
    cross-cycle alignment under tempo variation & pauses.
    """

    def __init__(self, dim: int, num_heads: int = 8, num_loops: int = 4, dropout: float = 0.15):
        super().__init__()
        self.num_loops = num_loops
        self.shared_block = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=num_heads,
            dim_feedforward=dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.loop_embed = nn.Embedding(num_loops, dim)
        self.mem_gate = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.Sigmoid(),
        )
        self.conf_head = nn.Sequential(
            nn.Linear(dim, 1),
            nn.Sigmoid(),
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, f_seq: torch.Tensor) -> tuple:
        # f_seq: (B, T, D)
        memory = f_seq
        loop_confs = []
        for step in range(self.num_loops):
            step_emb = self.loop_embed.weight[step].view(1, 1, -1)
            updated = self.shared_block(memory + step_emb)
            gate = self.mem_gate(torch.cat([memory, updated], dim=-1))
            memory = memory + gate * (updated - memory)
            # Confidence score per sample (tracks adaptive halting readiness)
            conf = self.conf_head(memory.mean(dim=1))  # (B, 1)
            loop_confs.append(conf)
        return self.norm(memory), torch.cat(loop_confs, dim=-1)


class MultiHeadTSMDecoder(nn.Module):
    """
    Computes H_s multi-head cosine self-similarity matrices S in R^(B, H_s, T, T)
    and decodes periodic diagonal patterns into per-frame density & global count.
    """

    def __init__(self, dim: int, num_sim_heads: int = 4, dropout: float = 0.2):
        super().__init__()
        self.num_sim_heads = num_sim_heads
        self.head_dim = dim // num_sim_heads
        self.sim_proj = nn.Linear(dim, dim, bias=False)

        self.conv2d = nn.Sequential(
            nn.Conv2d(num_sim_heads, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=2, dilation=2, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=4, dilation=4, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Dropout2d(dropout),
            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
        )
        # Fuse 2D TSM pooled features (128) + temporal embedding (dim)
        self.density_head = nn.Sequential(
            nn.Conv1d(dim + 128, 128, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(128, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.Conv1d(64, 1, kernel_size=1),
            nn.Softplus(),
        )

    def forward(self, z: torch.Tensor) -> tuple:
        # z: (B, T, D)
        B, T, D = z.shape
        q = self.sim_proj(z).view(B, T, self.num_sim_heads, self.head_dim).permute(0, 2, 1, 3)  # (B, H, T, d)
        q = F.normalize(q, dim=-1)
        sim = torch.matmul(q, q.transpose(-2, -1))  # (B, H, T, T)

        feat2d = self.conv2d(sim)                   # (B, 64, T, T)
        p_mean = feat2d.mean(dim=-1)                # (B, 64, T)
        p_max = feat2d.amax(dim=-1)                 # (B, 64, T)
        fused = torch.cat([z.transpose(1, 2), p_mean, p_max], dim=1)  # (B, D+128, T)
        density = self.density_head(fused).squeeze(1)                 # (B, T)
        return density, sim


class STFDCountNet(nn.Module):
    def __init__(
        self,
        in_channels: int = 7,
        num_joints: int = 17,
        seq_len: int = 256,
        dim: int = 256,
        num_heads: int = 8,
        num_temp_layers: int = 4,
        mode: str = "stfd",          # "stfd" or "loop"
        use_spatial: bool = True,
        use_motion: bool = True,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.mode = mode
        self.use_spatial = use_spatial
        self.use_motion = use_motion
        self.seq_len = seq_len

        self.joint_embed = nn.Sequential(
            nn.Linear(in_channels, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
        )
        self.joint_pos = nn.Parameter(torch.randn(1, 1, num_joints, dim) * 0.02)
        self.time_pos = nn.Parameter(torch.randn(1, seq_len, 1, dim) * 0.02)

        if use_spatial:
            self.spatial_encoder = nn.TransformerEncoderLayer(
                d_model=dim,
                nhead=max(4, num_heads // 2),
                dim_feedforward=dim * 2,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
        else:
            self.spatial_encoder = None

        self.joint_pool = AttentionJointPool(dim)

        if mode == "loop":
            self.temporal_encoder = LoopTemporalEncoder(
                dim=dim, num_heads=num_heads, num_loops=num_temp_layers, dropout=dropout
            )
        else:
            enc_layer = nn.TransformerEncoderLayer(
                d_model=dim,
                nhead=num_heads,
                dim_feedforward=dim * 2,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.temporal_encoder = nn.TransformerEncoder(enc_layer, num_layers=num_temp_layers)

        self.motion_comp = MultiScaleMotionCompensation(dim, scales=(1, 2, 4)) if use_motion else None
        self.tsm_decoder = MultiHeadTSMDecoder(dim, num_sim_heads=4, dropout=dropout)

        # Dedicated PAMS projection head (for self-supervised/auxiliary PAMS-TCC loss)
        self.pams_proj = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )

    def forward(self, x: torch.Tensor) -> dict:
        # x: (B, C=7, T, V=17)
        B, C, T, V = x.shape
        conf = x[:, -1:, :, :].permute(0, 2, 3, 1)  # (B, T, V, 1)
        h = x.permute(0, 2, 3, 1)                   # (B, T, V, C)

        # Interpolate time_pos if T differs from seq_len
        t_pos = self.time_pos
        if T != self.seq_len:
            t_pos = F.interpolate(
                t_pos.squeeze(2).transpose(1, 2), size=T, mode="linear", align_corners=False
            ).transpose(1, 2).unsqueeze(2)

        h = self.joint_embed(h) + self.joint_pos + t_pos  # (B, T, V, D)

        if self.spatial_encoder is not None:
            h_flat = h.reshape(B * T, V, -1)
            h = self.spatial_encoder(h_flat).reshape(B, T, V, -1)

        f_seq = self.joint_pool(h, joint_conf=conf)  # (B, T, D)

        loop_confs = None
        if self.mode == "loop":
            h_temp, loop_confs = self.temporal_encoder(f_seq)
        else:
            h_temp = self.temporal_encoder(f_seq)

        z = self.motion_comp(f_seq, h_temp) if self.motion_comp is not None else h_temp

        density, sim = self.tsm_decoder(z)           # (B, T), (B, H, T, T)
        count = density.sum(dim=-1)
        pams_emb = self.pams_proj(z).transpose(1, 2) # (B, D, T)

        out = {
            "density": density,
            "count": count,
            "z": z,
            "sim": sim,
            "emb": pams_emb,
        }
        if loop_confs is not None:
            out["loop_confs"] = loop_confs
        return out
