"""
Patch 1: Joint RepCount-A + UCFRep Training (Short-Clip Safe) + Multi-Scale TTA Consensus.
Fixes the aggressive 60% cropping issue that hurt short 2-4 rep UCFRep clips.
"""

import copy
import csv
import json
import os
import sys
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models.stfd_net import STFDCountNet
from src.losses.rac_losses import DensityCountingLoss, PAMSTemporalCycleLoss
from src.datasets.repcount_dataset import build_gaussian_density, horizontal_flip_kpts
from src.utils.synth_aug_v3 import (
    build_motion_features_v3 as build_motion_features,
    temporal_warp_fatigue,
    structured_occlusion_dropout,
)
from src.utils.metrics import compute_mae_obo


def resample_sequence(kpts: np.ndarray, density: np.ndarray, target_len: int = 256):
    T = kpts.shape[0]
    gt_sum = float(density.sum())
    if T == target_len:
        return kpts.astype(np.float32), density.astype(np.float32)
    src_idx = np.linspace(0.0, T - 1, target_len)
    lo = np.floor(src_idx).astype(np.int64)
    hi = np.clip(lo + 1, 0, T - 1)
    w = (src_idx - lo).astype(np.float32)
    k_res = (1.0 - w[:, None, None]) * kpts[lo] + w[:, None, None] * kpts[hi]
    d_res = (1.0 - w) * density[lo] + w * density[hi]
    if d_res.sum() > 1e-6:
        d_res = d_res * (gt_sum / float(d_res.sum()))
    return k_res.astype(np.float32), d_res.astype(np.float32)


def load_csv_samples(csv_path: str, skel_dir: str, source_tag: str):
    samples = []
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
            if gt_count <= 0:
                continue
            bounds = []
            raw_pts = [float(x) for x in row[4:] if x.strip() != ""]
            for i in range(0, len(raw_pts) - 1, 2):
                bounds.append((raw_pts[i], raw_pts[i + 1]))
            kpts = np.load(npy_path).astype(np.float32)
            T = kpts.shape[0]
            density = (
                build_gaussian_density(T, bounds)
                if bounds
                else np.full((T,), gt_count / max(T, 1), dtype=np.float32)
            )
            if density.sum() > 1e-6:
                density = density * (gt_count / float(density.sum()))
            samples.append(
                {
                    "name": stem,
                    "action": row[1].strip(),
                    "kpts": kpts,
                    "density": density,
                    "gt_count": gt_count,
                    "source": source_tag,
                }
            )
    return samples


class JointShortSafeDataset(Dataset):
    def __init__(self, samples: list, seq_len: int = 256, is_train: bool = True):
        self.samples = samples
        self.seq_len = seq_len
        self.is_train = is_train

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        kpts = item["kpts"].copy()
        density = item["density"].copy()
        gt_count = item["gt_count"]

        if self.is_train:
            if np.random.random() < 0.5:
                kpts = horizontal_flip_kpts(kpts)

            # Short-clip safe cropping: ONLY crop long sequences with >= 5 reps!
            T = kpts.shape[0]
            if T > 160 and gt_count >= 5 and np.random.random() < 0.5:
                crop_ratio = np.random.uniform(0.70, 1.0)
                c_len = max(96, int(T * crop_ratio))
                start = np.random.randint(0, T - c_len + 1)
                kpts = kpts[start : start + c_len]
                density = density[start : start + c_len]

            k_res, d_res = resample_sequence(kpts, density, self.seq_len)

            # Mild Gaussian coordinate jitter
            if np.random.random() < 0.5:
                k_res[:, :, :2] += np.random.normal(0.0, 0.008, size=k_res[:, :, :2].shape).astype(np.float32)

            # Mild structured occlusion dropout
            if np.random.random() < 0.35:
                k_res = structured_occlusion_dropout(k_res)

            x_a = build_motion_features(k_res)
            k_b, _ = temporal_warp_fatigue(k_res, d_res)
            x_b = build_motion_features(k_b)
            return {
                "x_a": torch.from_numpy(x_a),
                "x_b": torch.from_numpy(x_b),
                "density": torch.from_numpy(d_res),
                "gt_count": torch.tensor(float(d_res.sum()), dtype=torch.float32),
            }
        else:
            k_res, d_res = resample_sequence(kpts, density, self.seq_len)
            x_a = build_motion_features(k_res)
            x_flip = build_motion_features(horizontal_flip_kpts(k_res))
            return {
                "x_a": torch.from_numpy(x_a),
                "x_flip": torch.from_numpy(x_flip),
                "gt_count": torch.tensor(gt_count, dtype=torch.float32),
                "name": item["name"],
                "action": item["action"],
            }


@torch.no_grad()
def update_ema(ema_model, model, decay=0.99):
    for ep, mp in zip(ema_model.parameters(), model.parameters()):
        ep.data.mul_(decay).add_(mp.data, alpha=1.0 - decay)


@torch.no_grad()
def predict_multiscale_tta(model, samples, device, scales=(192, 256, 320)):
    model.eval()
    preds = []
    gts = []
    for item in samples:
        kpts = item["kpts"]
        density = item["density"]
        scale_preds = []
        for s in scales:
            k_res, _ = resample_sequence(kpts, density, s)
            x1 = torch.from_numpy(build_motion_features(k_res)).unsqueeze(0).to(device)
            x2 = torch.from_numpy(build_motion_features(horizontal_flip_kpts(k_res))).unsqueeze(0).to(device)
            p1 = float(model(x1)["density"].sum().item())
            p2 = float(model(x2)["density"].sum().item())
            scale_preds.append(0.5 * (p1 + p2))
        preds.append(float(np.median(scale_preds)))
        gts.append(float(item["gt_count"]))
    return np.array(preds, dtype=np.float32), np.array(gts, dtype=np.float32)


def train_one_branch(
    name: str,
    init_ckpt: str,
    layers: int,
    lambda_pams: float,
    train_samples: list,
    ucf_val_samples: list,
    save_dir: str,
    device,
    epochs: int = 55,
    lr: float = 3e-4,
):
    os.makedirs(save_dir, exist_ok=True)
    model = STFDCountNet(
        in_channels=7,
        num_joints=17,
        seq_len=256,
        dim=128,
        num_heads=8,
        num_temp_layers=layers,
        mode="loop",
        use_spatial=True,
        use_motion=True,
        dropout=0.15,
    ).to(device)

    ckpt = torch.load(init_ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"], strict=False)
    print(f"[{name}] Initialized from {init_ckpt} (layers={layers}, pams={lambda_pams})", flush=True)
    ema_model = copy.deepcopy(model).eval()

    train_ds = JointShortSafeDataset(train_samples, seq_len=256, is_train=True)
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=2, pin_memory=True, drop_last=True)

    cnt_criterion = DensityCountingLoss(count_weight=0.5, rel_weight=1.5)
    pams_criterion = PAMSTemporalCycleLoss(temperature=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=3e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda")

    best_score = 1e9
    best_m = None
    best_preds = None

    for epoch in range(1, epochs + 1):
        model.train()
        tot_loss, n_steps = 0.0, 0
        for batch in train_loader:
            x_a = batch["x_a"].to(device, non_blocking=True)
            x_b = batch["x_b"].to(device, non_blocking=True)
            gt_d = batch["density"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                out_a = model(x_a)
                l_cnt = cnt_criterion(out_a["density"], gt_d)
                if lambda_pams > 0:
                    out_b = model(x_b)
                    l_pams = pams_criterion(out_a["emb"], out_b["emb"])
                else:
                    l_pams = torch.tensor(0.0, device=device)
                loss = l_cnt + lambda_pams * l_pams
            scaler.scale(loss).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            scaler.step(optimizer)
            scaler.update()
            update_ema(ema_model, model, decay=0.99)
            tot_loss += loss.item()
            n_steps += 1
        scheduler.step()

        eval_net = ema_model if epoch >= 8 else model
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            preds, gts = predict_multiscale_tta(eval_net, ucf_val_samples, device, scales=(256,))
            m = compute_mae_obo(preds, gts)
            score = m["MAE"] - 0.15 * m["OBO"]
            print(f"[{name}] Ep {epoch:02d}/{epochs} | Loss={tot_loss/max(n_steps,1):.4f} | UCFRep Val MAE={m['MAE']:.4f} OBO={m['OBO']:.4f}", flush=True)
            if score < best_score:
                best_score = score
                best_m = m
                torch.save({"epoch": epoch, "model": eval_net.state_dict(), "val": m}, os.path.join(save_dir, "best.pt"))

    # Final multi-scale (192, 256, 320) evaluation on best checkpoint
    best_ckpt = torch.load(os.path.join(save_dir, "best.pt"), map_location="cpu", weights_only=False)
    model.load_state_dict(best_ckpt["model"])
    ms_preds, gts = predict_multiscale_tta(model, ucf_val_samples, device, scales=(192, 256, 320))
    ms_m = compute_mae_obo(ms_preds, gts)
    print(f"[{name} BEST Multi-Scale TTA] UCFRep Val MAE={ms_m['MAE']:.4f} | OBO={ms_m['OBO']:.4f}", flush=True)
    return ms_preds, gts, ms_m


def main():
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    rep_train = load_csv_samples("data/skeletons/train.csv", "data/skeletons/train", "repcount")
    ucf_train = load_csv_samples("data/ucfrep/skeletons/train.csv", "data/ucfrep/skeletons/train", "ucfrep")
    ucf_val = load_csv_samples("data/ucfrep/skeletons/val.csv", "data/ucfrep/skeletons/val", "ucfrep")

    # Joint training set: RepCount-A (1x) + UCFRep (3x upsampled so UCFRep dominates domain stats)
    joint_train = rep_train + ucf_train * 3
    print(f"[Joint Data] RepCount={len(rep_train)} + UCFRep*3={len(ucf_train)*3} -> Total={len(joint_train)} | UCFRep Val={len(ucf_val)}", flush=True)

    out_root = "experiments/ucfrep_joint_sota"
    os.makedirs(out_root, exist_ok=True)

    p1, gts, m1 = train_one_branch(
        name="Joint_L3_pams015",
        init_ckpt="experiments/sweep_pams_0.15/best.pt",
        layers=3,
        lambda_pams=0.15,
        train_samples=joint_train,
        ucf_val_samples=ucf_val,
        save_dir=os.path.join(out_root, "branch_L3"),
        device=device,
        epochs=55,
        lr=3e-4,
    )

    p2, _, m2 = train_one_branch(
        name="Joint_L4_pams008",
        init_ckpt="experiments/sweep_loops_4/best.pt",
        layers=4,
        lambda_pams=0.08,
        train_samples=joint_train,
        ucf_val_samples=ucf_val,
        save_dir=os.path.join(out_root, "branch_L4"),
        device=device,
        epochs=55,
        lr=3e-4,
    )

    # Also include existing ucfrep_finetune_from_repcount for 3-model median consensus if available
    preds_list = [p1, p2]
    if os.path.exists("experiments/ucfrep_finetune_from_repcount/best.pt"):
        m3_net = STFDCountNet(
            in_channels=7, num_joints=17, seq_len=256, dim=128,
            num_heads=8, num_temp_layers=4, mode="loop",
            use_spatial=True, use_motion=True, dropout=0.15,
        ).to(device)
        m3_net.load_state_dict(torch.load("experiments/ucfrep_finetune_from_repcount/best.pt", map_location="cpu", weights_only=False)["model"], strict=False)
        p3, _ = predict_multiscale_tta(m3_net, ucf_val, device, scales=(192, 256, 320))
        m3 = compute_mae_obo(p3, gts)
        print(f"[Prev_Finetune_L4 Multi-Scale] UCFRep Val MAE={m3['MAE']:.4f} | OBO={m3['OBO']:.4f}", flush=True)
        preds_list.append(p3)
    else:
        m3 = None

    ens_2 = 0.5 * (p1 + p2)
    m_ens2 = compute_mae_obo(ens_2, gts)
    ens_med = np.median(np.stack(preds_list, axis=0), axis=0)
    m_med = compute_mae_obo(ens_med, gts)

    summary = {
        "n_ucfrep_val": len(ucf_val),
        "branch_L3_pams015": m1,
        "branch_L4_pams008": m2,
        "prev_finetune_ms": m3,
        "joint_2model_mean": m_ens2,
        "joint_3model_median": m_med,
    }
    print("\n=== UCFREP JOINT SOTA SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    with open(os.path.join(out_root, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
