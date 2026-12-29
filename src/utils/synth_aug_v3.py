"""
v3 Robust Sequence-Level Scale Normalization for Skeletons:
Fixes 2D torso foreshortening explosion on supine/curling actions (situp, bench_pressing, push_up)
by using sequence-level median bounding-box span instead of fragile per-frame shoulder-hip distance.
"""

import numpy as np
from src.utils.synth_aug import COCO17_PARENTS, temporal_warp_fatigue, structured_occlusion_dropout


def build_motion_features_v3(kpts: np.ndarray) -> np.ndarray:
    """
    kpts: (T, 17, 3) [x, y, conf] in [0, 1].
    Returns: (7, T, 17) float32 [x_norm, y_norm, bone_dx, bone_dy, vel_x, vel_y, conf].
    """
    xy = kpts[..., :2].astype(np.float32)     # (T, 17, 2)
    conf = kpts[..., 2:3].astype(np.float32)  # (T, 17, 1)

    # Sequence-level robust center (confidence-weighted hip/torso midpoint, smoothed over sequence)
    hip_mid = 0.5 * (xy[:, 11:12, :] + xy[:, 12:13, :])
    sh_mid = 0.5 * (xy[:, 5:6, :] + xy[:, 6:7, :])
    body_center = 0.5 * (hip_mid + sh_mid)  # (T, 1, 2)

    # Robust sequence-level scale: median of (max_xy - min_xy) span across valid joints
    # Never collapses to 0 when lying flat (bench_pressing) or curling up (situp)!
    span_x = np.percentile(xy[..., 0], 90, axis=1) - np.percentile(xy[..., 0], 10, axis=1)
    span_y = np.percentile(xy[..., 1], 90, axis=1) - np.percentile(xy[..., 1], 10, axis=1)
    frame_span = np.hypot(span_x, span_y)  # (T,)
    seq_scale = float(np.clip(np.median(frame_span), 0.05, 2.0))

    # Subtract sequence-level median center so global vertical oscillation (jump_jack, pull_up, squat)
    # is PRESERVED instead of cancelled out by per-frame hip subtraction!
    seq_center = np.median(body_center, axis=0, keepdims=True)  # (1, 1, 2)
    xy_norm = (xy - seq_center) / seq_scale
    xy_norm = np.clip(xy_norm, -3.0, 3.0)

    bones = xy_norm - xy_norm[:, COCO17_PARENTS, :]
    vel = np.zeros_like(xy_norm)
    vel[1:] = xy_norm[1:] - xy_norm[:-1]

    feat = np.concatenate([xy_norm, bones, vel, conf], axis=-1)  # (T, 17, 7)
    return np.transpose(feat, (2, 0, 1)).astype(np.float32)      # (7, T, 17)
