"""
RepCountSkeletonDataset v2:
- Subsamples frames by frame_step=2 (so window_size=128 covers 256 raw frames = ~8.5s!)
- Caches all skeletons in RAM (~30MB total -> 10x faster training!)
- Horizontal flip (left/right COCO-17 swap) + multi-crop sampling (samples_per_video=4) + PAMS tempo warp.
"""

import csv
import os
import numpy as np
import torch
from torch.utils.data import Dataset

from src.utils.synth_aug import (
    build_motion_features,
    temporal_warp_fatigue,
    structured_occlusion_dropout,
)

COCO17_FLIP_IDX = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]


def horizontal_flip_kpts(kpts: np.ndarray) -> np.ndarray:
    out = kpts.copy()
    out[..., 0] = 1.0 - out[..., 0]
    return out[:, COCO17_FLIP_IDX, :]


def build_gaussian_density(num_frames: int, cycle_bounds: list, sigma_ratio: float = 0.22) -> np.ndarray:
    density = np.zeros((num_frames,), dtype=np.float32)
    t_grid = np.arange(num_frames, dtype=np.float32)
    for start, end in cycle_bounds:
        s = max(0, int(start))
        e = min(num_frames - 1, int(end))
        if e <= s:
            continue
        mid = 0.5 * (s + e)
        sigma = max(1.0, (e - s) * sigma_ratio)
        g = np.exp(-0.5 * ((t_grid - mid) / sigma) ** 2)
        g_sum = g.sum()
        if g_sum > 1e-6:
            density += g / g_sum
    return density


def subsample_sequence(kpts: np.ndarray, density: np.ndarray, step: int = 2):
    if step <= 1:
        return kpts, density
    gt_sum = float(density.sum())
    k_sub = kpts[::step]
    d_sub = density[::step].copy()
    if d_sub.sum() > 1e-6:
        d_sub *= gt_sum / float(d_sub.sum())
    return k_sub, d_sub


def pad_or_crop_window(kpts: np.ndarray, density: np.ndarray, window_size: int):
    T = kpts.shape[0]
    if T >= window_size:
        start_idx = np.random.randint(0, T - window_size + 1)
        return kpts[start_idx : start_idx + window_size], density[start_idx : start_idx + window_size]
    pad_len = window_size - T
    k_pad = np.repeat(kpts[-1:], pad_len, axis=0)
    d_pad = np.zeros((pad_len,), dtype=np.float32)
    return np.concatenate([kpts, k_pad], axis=0), np.concatenate([density, d_pad], axis=0)


class RepCountSkeletonDataset(Dataset):
    def __init__(
        self,
        csv_path: str,
        skel_dir: str,
        window_size: int = 128,
        frame_step: int = 2,
        samples_per_video: int = 4,
        is_train: bool = True,
        enable_pams_aug: bool = True,
    ):
        self.window_size = window_size
        self.frame_step = frame_step
        self.samples_per_video = samples_per_video if is_train else 1
        self.is_train = is_train
        self.enable_pams_aug = enable_pams_aug
        self.samples = []

        with open(csv_path, "r", encoding="utf-8-sig") as f:
            reader = csv.reader(f)
            next(reader, None)
            for row in reader:
                if len(row) < 4:
                    continue
                name = row[2].strip()
                stem = os.path.splitext(os.path.basename(name))[0]
                npy_path = os.path.join(skel_dir, f"{stem}.npy")
                if not os.path.exists(npy_path):
                    continue
                try:
                    gt_count = float(row[3])
                except ValueError:
                    continue
                bounds = []
                raw_pts = [float(x) for x in row[4:] if x.strip() != ""]
                for i in range(0, len(raw_pts) - 1, 2):
                    bounds.append((raw_pts[i], raw_pts[i + 1]))

                kpts = np.load(npy_path).astype(np.float32)
                T = kpts.shape[0]
                if len(bounds) > 0:
                    density = build_gaussian_density(T, bounds)
                else:
                    density = np.full((T,), gt_count / max(T, 1), dtype=np.float32)
                kpts, density = subsample_sequence(kpts, density, step=frame_step)
                self.samples.append({
                    "name": stem,
                    "action": row[1].strip(),
                    "kpts": kpts,
                    "density": density,
                    "gt_count": gt_count,
                })

    def __len__(self):
        return len(self.samples) * self.samples_per_video

    def __getitem__(self, idx):
        item = self.samples[idx % len(self.samples)]
        kpts = item["kpts"]
        density = item["density"]

        if self.is_train:
            if np.random.random() < 0.5:
                kpts = horizontal_flip_kpts(kpts)
            k_win, d_win = pad_or_crop_window(kpts, density, self.window_size)
            if self.enable_pams_aug:
                k_a = structured_occlusion_dropout(k_win, occ_ratio=np.random.uniform(0.0, 0.2)) if np.random.random() < 0.5 else k_win
                fatigue = float(np.random.uniform(0.75, 1.55))
                k_b, _ = temporal_warp_fatigue(k_win, d_win, fatigue_power=fatigue)
            else:
                k_a, k_b = k_win, k_win
            return {
                "x_a": torch.from_numpy(build_motion_features(k_a)),
                "x_b": torch.from_numpy(build_motion_features(k_b)),
                "density": torch.from_numpy(d_win),
                "gt_count": torch.tensor(float(d_win.sum()), dtype=torch.float32),
            }
        return {
            "name": item["name"],
            "kpts": kpts,
            "density": density,
            "gt_count": float(item["gt_count"]),
        }


class SyntheticPeriodicSkeletonDataset(Dataset):
    def __init__(self, num_samples: int = 400, window_size: int = 128, is_train: bool = True, seed: int = 42):
        self.window_size = window_size
        self.is_train = is_train
        self.rng = np.random.default_rng(seed)
        self.data = []
        for _ in range(num_samples):
            T = window_size if is_train else int(self.rng.integers(64, 180))
            reps = float(self.rng.integers(2, 9))
            t = np.linspace(0.0, 1.0, T, dtype=np.float32)
            phase = 2.0 * np.pi * reps * (t ** float(self.rng.uniform(0.8, 1.4)))
            kpts = np.zeros((T, 17, 3), dtype=np.float32)
            kpts[:, :, 0] = np.linspace(0.4, 0.6, 17)[None, :] + 0.03 * np.sin(phase)[:, None]
            kpts[:, :, 1] = np.linspace(0.2, 0.8, 17)[None, :] + 0.08 * np.cos(phase)[:, None]
            kpts[:, :, 2] = self.rng.uniform(0.8, 0.99, size=(T, 17)).astype(np.float32)
            density = np.clip(np.gradient(phase) / (2.0 * np.pi), 0.0, None).astype(np.float32)
            density *= reps / max(density.sum(), 1e-6)
            self.data.append((kpts, density, reps))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        kpts, density, reps = self.data[idx]
        if self.is_train:
            return {
                "x_a": torch.from_numpy(build_motion_features(kpts)),
                "x_b": torch.from_numpy(build_motion_features(kpts)),
                "density": torch.from_numpy(density),
                "gt_count": torch.tensor(reps, dtype=torch.float32),
            }
        return {"name": f"synth_{idx:04d}", "kpts": kpts, "density": density, "gt_count": reps}
