import os, sys, json, time, copy, argparse, random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, "/opt/data/bs/EdgeFitCount")
from src.models.stfd_net import STFDCountNet, MultiScaleMotionCompensation
from src.losses.rac_losses import DensityCountingLoss, PAMSTemporalCycleLoss
from scripts.train_stfd_sota import FullVideoRepCountDataset, evaluate_full_video, update_ema

def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

class AblatedLoopEncoder(nn.Module):
    def __init__(self, dim=128, num_heads=8, num_loops=4, dropout=0.15, use_step_emb=True, fixed_gate=False):
        super().__init__()
        self.num_loops = num_loops
        self.use_step_emb = use_step_emb
        self.fixed_gate = fixed_gate
        self.shared_block = nn.TransformerEncoderLayer(
            d_model=dim, nhead=num_heads, dim_feedforward=dim * 2,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True
        )
        if use_step_emb:
            self.loop_embed = nn.Embedding(num_loops, dim)
        if not fixed_gate:
            self.mem_gate = nn.Sequential(nn.Linear(dim * 2, dim), nn.Sigmoid())
        self.conf_head = nn.Sequential(nn.Linear(dim, 1), nn.Sigmoid())
        self.norm = nn.LayerNorm(dim)

    def forward(self, f_seq):
        memory = f_seq
        loop_confs = []
        for step in range(self.num_loops):
            inp = memory + self.loop_embed.weight[step].view(1, 1, -1) if self.use_step_emb else memory
            updated = self.shared_block(inp)
            if self.fixed_gate:
                memory = 0.5 * memory + 0.5 * updated
            else:
                gate = self.mem_gate(torch.cat([memory, updated], dim=-1))
                memory = memory + gate * (updated - memory)
            loop_confs.append(self.conf_head(memory.mean(dim=1)))
        return self.norm(memory), torch.cat(loop_confs, dim=-1)

def build_variant(name: str):
    if name == "Full_L4":
        return STFDCountNet(7, 17, 256, 128, 8, 4, mode="loop", use_spatial=True, use_motion=True)
    if name == "NoStep_L4":
        m = STFDCountNet(7, 17, 256, 128, 8, 4, mode="loop", use_spatial=True, use_motion=True)
        m.temporal_encoder = AblatedLoopEncoder(128, 8, 4, use_step_emb=False, fixed_gate=False)
        return m
    elif name == "FixedGate_L4":
        m = STFDCountNet(7, 17, 256, 128, 8, 4, mode="loop", use_spatial=True, use_motion=True)
        m.temporal_encoder = AblatedLoopEncoder(128, 8, 4, use_step_emb=True, fixed_gate=True)
        return m
    elif name == "NoMotion_L4":
        return STFDCountNet(7, 17, 256, 128, 8, 4, mode="loop", use_spatial=True, use_motion=False)
    elif name == "SingleScaleMotion_L4":
        m = STFDCountNet(7, 17, 256, 128, 8, 4, mode="loop", use_spatial=True, use_motion=True)
        m.motion_comp = MultiScaleMotionCompensation(128, scales=(1,))
        return m
    else:
        # DEPTH_FALLBACK: reuse exact Table-2 variant builders
        import scripts.exp_loop_controlled_ablation_and_depth_qdq as B
        return B.build_variant(name)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True)
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out_dir = "experiments/component_ablation_l4"
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device(f"cuda:{args.gpu}")
    seed_everything(args.seed)

    train_ds = FullVideoRepCountDataset("data/skeletons/train.csv", "data/skeletons/train", seq_len=256, is_train=True)
    val_ds = FullVideoRepCountDataset("data/skeletons/valid.csv", "data/skeletons/valid", seq_len=256, is_train=False)
    test_ds = FullVideoRepCountDataset("data/skeletons/test.csv", "data/skeletons/test", seq_len=256, is_train=False)
    train_loader = DataLoader(train_ds, batch_size=24, shuffle=True, num_workers=2, pin_memory=True, drop_last=True)

    model = build_variant(args.variant).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    ema_model = copy.deepcopy(model)
    cnt_crit = DensityCountingLoss(count_weight=0.5, rel_weight=1.5)
    pams_crit = PAMSTemporalCycleLoss(temperature=0.1)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=3e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda")

    best_score, best_state, best_val, best_ep = 1e9, None, None, 0
    t0 = time.time()
    print(f"[{args.variant}] START gpu={args.gpu} params={n_params} epochs={args.epochs}", flush=True)
    for ep in range(1, args.epochs + 1):
        model.train()
        for batch in train_loader:
            x_a = batch["x_a"].to(device, non_blocking=True)
            x_b = batch["x_b"].to(device, non_blocking=True)
            gt_d = batch["density"].to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                oa = model(x_a)
                ob = model(x_b)
                loss = cnt_crit(oa["density"], gt_d) + 0.15 * pams_crit(oa["emb"], ob["emb"])
            scaler.scale(loss).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            scaler.step(opt)
            scaler.update()
            update_ema(ema_model, model, decay=0.992)
        sched.step()
        eval_net = ema_model if ep >= 15 else model
        vm = evaluate_full_video(eval_net, val_ds, device, use_tta=False)
        sc = vm["MAE"] - 0.12 * vm["OBO"]
        if sc < best_score:
            best_score, best_val, best_ep = sc, vm, ep
            best_state = copy.deepcopy(eval_net.state_dict())
        if ep == 1 or ep % 20 == 0 or ep == args.epochs:
            print("[%s] ep %03d/%d elapsed=%.0fs best_ep=%d val_MAE=%.4f val_OBO=%.4f" % (args.variant, ep, args.epochs, time.time()-t0, best_ep, best_val["MAE"], best_val["OBO"]), flush=True)

    model.load_state_dict(best_state)
    SUF = "" if args.seed == 42 else "_s%d" % args.seed
    ts = evaluate_full_video(model, test_ds, device, use_tta=False)
    tt = evaluate_full_video(model, test_ds, device, use_tta=True)
    res = {"variant": args.variant, "seed": args.seed, "params": n_params, "best_epoch": best_ep, "elapsed_s": round(time.time()-t0, 1),
           "val": {k: float(v) for k, v in best_val.items()},
           "test_single": {k: float(v) for k, v in ts.items()},
           "test_tta": {k: float(v) for k, v in tt.items()}}
    torch.save({"model": best_state, **res}, os.path.join(out_dir, f"{args.variant}{SUF}_best.pt"))
    with open(os.path.join(out_dir, f"{args.variant}{SUF}.json"), "w") as f:
        json.dump(res, f, indent=2)
    print("[%s] DONE single MAE=%.4f OBO=%.4f | tta MAE=%.4f OBO=%.4f (%.0fs)" % (args.variant, ts["MAE"], ts["OBO"], tt["MAE"], tt["OBO"], time.time()-t0), flush=True)

if __name__ == "__main__":
    main()
