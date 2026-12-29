"""
Procedural Hard-Scenario Skeleton Augmentations ("多快好省" 困难样本合成工具):
1. temporal_warp_fatigue: Simulates fast-start, slow-fatigue, mid-pause tempo variation.
2. structured_occlusion_dropout: Simulates multi-person side-body occlusion + low confidence.
3. build_motion_features: Converts raw (T, V, 3) [x, y, conf] to (7, T, V) [x, y, bx, by, vx, vy, conf].
"""

import numpy as np

# Standard COCO-17 parent joint index for bone vectors
COCO17_PARENTS = [0, 0, 0, 1, 2, 0, 0, 5, 6, 7, 8, 5, 6, 11, 12, 13, 14]
LEFT_BODY_JOINTS = [1, 3, 5, 7, 9, 11, 13, 15]
RIGHT_BODY_JOINTS = [2, 4, 6, 8, 10, 12, 14, 16]


def build_motion_features(kpts: np.ndarray) -> np.ndarray:
    """
    kpts: (T, V, 3) where last dim is [x, y, conf] normalized to person bbox.
    Returns: (7, T, V) float32 tensor [x, y, bone_dx, bone_dy, vel_x, vel_y, conf].
    """
    xy = kpts[..., :2].astype(np.float32)       # (T, V, 2)
    conf = kpts[..., 2:3].astype(np.float32)    # (T, V, 1)

    # Center by hip midpoint (joints 11, 12) and scale by torso height
    hip_center = 0.5 * (xy[:, 11:12, :] + xy[:, 12:13, :])
    shoulder_center = 0.5 * (xy[:, 5:6, :] + xy[:, 6:7, :])
    scale = np.linalg.norm(shoulder_center - hip_center, axis=-1, keepdims=True)
    scale = np.clip(scale, 1e-3, None)
    xy_norm = (xy - hip_center) / scale

    # Bone vectors
    bones = xy_norm - xy_norm[:, COCO17_PARENTS, :]

    # First-order temporal velocity
    vel = np.zeros_like(xy_norm)
    vel[1:] = xy_norm[1:] - xy_norm[:-1]

    feat = np.concatenate([xy_norm, bones, vel, conf], axis=-1)  # (T, V, 7)
    return np.transpose(feat, (2, 0, 1)).astype(np.float32)      # (7, T, V)


def temporal_warp_fatigue(
    kpts: np.ndarray,
    density: np.ndarray,
    fatigue_power: float = 1.6,
    pause_frames: int = 0,
) -> tuple:
    """
    Non-uniform temporal resampling simulating fast start -> slow fatigued end + optional pause.
    kpts: (T, V, 3), density: (T,)
    """
    T = kpts.shape[0]
    u = np.linspace(0.0, 1.0, T)
    # Power curve warps time non-linearly while preserving total integral of density
    src_t = (u ** fatigue_power) * (T - 1)
    idx_lo = np.floor(src_t).astype(np.int64)
    idx_hi = np.clip(idx_lo + 1, 0, T - 1)
    w = (src_t - idx_lo)[:, None, None]

    warped_kpts = (1.0 - w) * kpts[idx_lo] + w * kpts[idx_hi]
    # Preserve total count integral on density
    gt_sum = float(density.sum())
    warped_density = (1.0 - w[:, 0, 0]) * density[idx_lo] + w[:, 0, 0] * density[idx_hi]
    if warped_density.sum() > 1e-6:
        warped_density = warped_density * (gt_sum / warped_density.sum())

    if pause_frames > 0 and T > 10:
        mid = T // 2
        pause_k = np.repeat(warped_kpts[mid : mid + 1], pause_frames, axis=0)
        pause_d = np.zeros((pause_frames,), dtype=warped_density.dtype)
        warped_kpts = np.concatenate([warped_kpts[:mid], pause_k, warped_kpts[mid:]], axis=0)
        warped_density = np.concatenate([warped_density[:mid], pause_d, warped_density[mid:]], axis=0)

    return warped_kpts, warped_density


def structured_occlusion_dropout(
    kpts: np.ndarray,
    occ_ratio: float = 0.25,
    rng: np.random.Generator = None,
) -> np.ndarray:
    """Simulates half-body occlusion for a contiguous segment with noisy coords & low conf."""
    rng = rng or np.random.default_rng()
    out = kpts.copy()
    T = out.shape[0]
    seg_len = max(1, int(T * occ_ratio))
    start = int(rng.integers(0, max(1, T - seg_len + 1)))
    joints = LEFT_BODY_JOINTS if rng.random() < 0.5 else RIGHT_BODY_JOINTS
    out[start : start + seg_len, joints, :2] += rng.normal(0.0, 0.15, size=(seg_len, len(joints), 2))
    out[start : start + seg_len, joints, 2] *= rng.uniform(0.05, 0.25)
    return out
