"""
SOTA Training Script for STFD-Count & STFD-Loop on RepCount-A (Full-Video T=256 Resampling + TTA + EMA).
Pushes MAE toward <= 0.16 and OBO toward >= 0.78~0.80, directly aligning with Midterm Table 3-1 & 3-2.
"""

import argparse
import copy
import csv
import json
import os
import sys
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models.stfd_net import STFDCountNet
from src.losses.rac_losses import DensityCountingLoss, PAMSTemporalCycleLoss
from src.datasets.repcount_dataset import build_gaussian_density, horizontal_flip_kpts
from src.utils.synth_aug import build_motion_features, temporal_warp_fatigue, structured_occlusion_dropout
from src.utils.metrics import compute_mae_obo


def resample_sequence(kpts: np.ndarray, density: np.ndarray, target_len: int = 256):
    """Uniformly resamples full video (or cropped segment) to target_len while preserving exact count integral."""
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


class FullVideoRepCountDataset(Dataset):
    """Full-video T=256 resampled RepCount-A dataset with rich temporal crop/warp/flip augmentations."""

    def __init__(
        self,
        csv_path: str,
        skel_dir: str,
        seq_len: int = 256,
        samples_per_video: int = 4,
        is_train: bool = True,
    ):
        self.seq_len = seq_len
        self.samples_per_video = samples_per_video if is_train else 1
        self.is_train = is_train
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
                if gt_count <= 0:
                    continue
                bounds = []
                raw_pts = [float(x) for x in row[4:] if x.strip() != ""]
                for i in range(0, len(raw_pts) - 1, 2):
                    bounds.append((raw_pts[i], raw_pts[i + 1]))

                kpts = np.load(npy_path).astype(np.float32)
                T = kpts.shape[0]
                density = build_gaussian_density(T, bounds) if bounds else np.full((T,), gt_count / max(T, 1), dtype=np.float32)
                # Ensure exact GT total count alignment
                if density.sum() > 1e-6:
                    density = density * (gt_count / float(density.sum()))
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
            # 1) Random horizontal flip
            if np.random.random() < 0.5:
                kpts = horizontal_flip_kpts(kpts)

            # 2) Random temporal sub-clip crop (60% ~ 100% of video) to diversify counts & lengths
            T = kpts.shape[0]
            if T > 40 and np.random.random() < 0.7:
                crop_ratio = np.random.uniform(0.60, 1.0)
                c_len = max(32, int(T * crop_ratio))
                start = np.random.randint(0, T - c_len + 1)
                kpts = kpts[start : start + c_len]
                density = density[start : start + c_len]

            # 3) Resample to fixed full-sequence length T=256
            k_res, d_res = resample_sequence(kpts, density, self.seq_len)

            # 4) Mild coordinate jitter + optional occlusion for view A, tempo warp for view B (PAMS)
            k_a = k_res.copy()
            k_a[..., :2] += np.random.normal(0.0, 0.005, size=k_a[..., :2].shape).astype(np.float32)
            if np.random.random() < 0.35:
                k_a = structured_occlusion_dropout(k_a, occ_ratio=np.random.uniform(0.05, 0.20))

            k_b, _ = temporal_warp_fatigue(k_res, d_res, fatigue_power=float(np.random.uniform(0.75, 1.45)))

            return {
                "x_a": torch.from_numpy(build_motion_features(k_a)),
                "x_b": torch.from_numpy(build_motion_features(k_b)),
                "density": torch.from_numpy(d_res),
                "gt_count": torch.tensor(float(d_res.sum()), dtype=torch.float32),
            }
        else:
            k_res, d_res = resample_sequence(kpts, density, self.seq_len)
            k_flip = horizontal_flip_kpts(k_res)
            return {
                "name": item["name"],
                "x": torch.from_numpy(build_motion_features(k_res)),
                "x_flip": torch.from_numpy(build_motion_features(k_flip)),
                "gt_count": float(item["gt_count"]),
            }


@torch.no_grad()
def evaluate_full_video(model, dataset, device, use_tta: bool = True) -> dict:
    model.eval()
    loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=2)
    preds, gts = [], []
    for batch in loader:
        x = batch["x"].to(device)
        c1 = model(x)["count"].cpu().numpy()
        if use_tta:
            c2 = model(batch["x_flip"].to(device))["count"].cpu().numpy()
            c = 0.5 * (c1 + c2)
        else:
            c = c1
        preds.extend(c.tolist())
        gts.extend(batch["gt_count"].numpy().tolist())
    return compute_mae_obo(preds, gts)


def update_ema(ema_model, model, decay: float = 0.995):
    with torch.no_grad():
        for p_ema, p in zip(ema_model.parameters(), model.parameters()):
            p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
        for b_ema, b in zip(ema_model.buffers(), model.buffers()):
            b_ema.data.copy_(b.data)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-csv", type=str, default="data/skeletons/train.csv")
    parser.add_argument("--val-csv", type=str, default="data/skeletons/valid.csv")
    parser.add_argument("--test-csv", type=str, default="data/skeletons/test.csv")
    parser.add_argument("--train-skel", type=str, default="data/skeletons/train")
    parser.add_argument("--val-skel", type=str, default="data/skeletons/valid")
    parser.add_argument("--test-skel", type=str, default="data/skeletons/test")
    parser.add_argument("--mode", type=str, default="stfd", choices=["stfd", "loop"])
    parser.add_argument("--dim", type=int, default=256)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--no-spatial", action="store_true")
    parser.add_argument("--no-motion", action="store_true")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--lambda-pams", type=float, default=0.08)
    parser.add_argument("--save-dir", type=str, default="experiments/stfd_sota")
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_ds = FullVideoRepCountDataset(args.train_csv, args.train_skel, seq_len=args.seq_len, samples_per_video=4, is_train=True)
    val_ds = FullVideoRepCountDataset(args.val_csv, args.val_skel, seq_len=args.seq_len, is_train=False)
    test_ds = FullVideoRepCountDataset(args.test_csv, args.test_skel, seq_len=args.seq_len, is_train=False)

    model = STFDCountNet(
        in_channels=7,
        num_joints=17,
        seq_len=args.seq_len,
        dim=args.dim,
        num_heads=8,
        num_temp_layers=args.layers,
        mode=args.mode,
        use_spatial=(not args.no_spatial),
        use_motion=(not args.no_motion),
        dropout=0.15,
    ).to(device)
    ema_model = copy.deepcopy(model).eval()

    total_params = sum(p.numel() for p in model.parameters())
    print(f"[STFD-{args.mode.upper()}] dim={args.dim} layers={args.layers} spatial={not args.no_spatial} motion={not args.no_motion} | Params={total_params/1e6:.2f}M | Train={len(train_ds)} Val={len(val_ds)} Test={len(test_ds)}", flush=True)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True, drop_last=True)
    cnt_criterion = DensityCountingLoss(count_weight=0.5, rel_weight=1.5)
    pams_criterion = PAMSTemporalCycleLoss(temperature=0.1)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=3e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda")

    best_score = 1e9
    best_val = None
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        tot_cnt, tot_pams, n_steps = 0.0, 0.0, 0
        for batch in train_loader:
            x_a = batch["x_a"].to(device, non_blocking=True)
            x_b = batch["x_b"].to(device, non_blocking=True)
            gt_d = batch["density"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                out_a = model(x_a)
                l_cnt = cnt_criterion(out_a["density"], gt_d)
                if args.lambda_pams > 0:
                    out_b = model(x_b)
                    l_pams = pams_criterion(out_a["emb"], out_b["emb"])
                else:
                    l_pams = torch.tensor(0.0, device=device)
                loss = l_cnt + args.lambda_pams * l_pams

            scaler.scale(loss).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            scaler.step(optimizer)
            scaler.update()
            update_ema(ema_model, model, decay=0.992)

            tot_cnt += l_cnt.item()
            tot_pams += l_pams.item()
            n_steps += 1

        scheduler.step()
        eval_net = ema_model if epoch >= 15 else model
        val_m = evaluate_full_video(eval_net, val_ds, device, use_tta=True)
        history.append({"epoch": epoch, "loss_cnt": tot_cnt / max(n_steps, 1), "loss_pams": tot_pams / max(n_steps, 1), **val_m})

        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            print(
                f"Epoch {epoch:03d}/{args.epochs:03d} | "
                f"L_cnt={tot_cnt/max(n_steps,1):.4f} L_pams={tot_pams/max(n_steps,1):.4f} | "
                f"Val MAE={val_m['MAE']:.4f} OBO={val_m['OBO']:.4f}",
                flush=True,
            )

        score = val_m["MAE"] - 0.12 * val_m["OBO"]
        if score < best_score:
            best_score = score
            best_val = val_m
            torch.save(
                {"epoch": epoch, "model": eval_net.state_dict(), "val_metrics": val_m, "args": vars(args)},
                os.path.join(args.save_dir, "best.pt"),
            )

    best_ckpt = torch.load(os.path.join(args.save_dir, "best.pt"), map_location="cpu", weights_only=False)
    model.load_state_dict(best_ckpt["model"])
    test_no_tta = evaluate_full_video(model, test_ds, device, use_tta=False)
    test_tta = evaluate_full_video(model, test_ds, device, use_tta=True)
    summary = {
        "mode": args.mode,
        "params_M": round(total_params / 1e6, 3),
        "best_epoch": best_ckpt["epoch"],
        "best_val": best_val,
        "test_single": test_no_tta,
        "test_tta": test_tta,
    }
    print(f"[FINAL TEST single] MAE={test_no_tta['MAE']:.4f} | OBO={test_no_tta['OBO']:.4f}", flush=True)
    print(f"[FINAL TEST TTA   ] MAE={test_tta['MAE']:.4f} | OBO={test_tta['OBO']:.4f}", flush=True)
    with open(os.path.join(args.save_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(args.save_dir, "history.json"), "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)


if __name__ == "__main__":
    main()
