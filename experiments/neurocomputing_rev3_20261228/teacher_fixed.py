import os, sys, json, time, copy
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, '/opt/data/bs/EdgeFitCount')
from src.losses.rac_losses import DensityCountingLoss, PAMSTemporalCycleLoss
from scripts.exp_component_ablation_l4 import build_variant, seed_everything, update_ema
from scripts.exp_loop_controlled_ablation_and_depth_qdq import FullVideoRepCountDataset, evaluate_full_video

OUT_DIR = '/opt/data/bs/EdgeFitCount/experiments/neurocomputing_rev3_20261228'
CLEAN_CSV = os.path.join(OUT_DIR, 'train_clean.csv')


def train_teacher_clean(variant, device, seed=42, epochs=120):
    seed_everything(seed)
    train_ds = FullVideoRepCountDataset(CLEAN_CSV, 'data/skeletons/train', seq_len=256, is_train=True)
    val_ds = FullVideoRepCountDataset('data/skeletons/valid.csv', 'data/skeletons/valid', seq_len=256, is_train=False)
    test_ds = FullVideoRepCountDataset('data/skeletons/test.csv', 'data/skeletons/test', seq_len=256, is_train=False)
    train_loader = DataLoader(train_ds, batch_size=24, shuffle=True, num_workers=2, pin_memory=True, drop_last=True)

    model = build_variant(variant).to(device)
    ema_model = copy.deepcopy(model)
    cnt_crit = DensityCountingLoss(count_weight=0.5, rel_weight=1.5)
    pams_crit = PAMSTemporalCycleLoss(temperature=0.1)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=3e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler('cuda')

    best_score, best_state, best_val, best_ep = 1e9, None, None, 0
    t0 = time.time()
    print(f'[CleanTeacher {variant}] START seed={seed} train_n={len(train_ds)}', flush=True)
    for ep in range(1, epochs + 1):
        model.train()
        for batch in train_loader:
            x_a = batch['x_a'].to(device, non_blocking=True)
            x_b = batch['x_b'].to(device, non_blocking=True)
            gt_d = batch['density'].to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda'):
                oa = model(x_a)
                ob = model(x_b)
                loss = cnt_crit(oa['density'], gt_d) + 0.15 * pams_crit(oa['emb'], ob['emb'])
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            scaler.step(opt)
            scaler.update()
            update_ema(ema_model, model, decay=0.992)
        sched.step()
        eval_net = ema_model if ep >= 15 else model
        vm = evaluate_full_video(eval_net, val_ds, device, use_tta=False)
        sc = vm['MAE'] - 0.12 * vm['OBO']
        if sc < best_score:
            best_score, best_val, best_ep = sc, vm, ep
            best_state = copy.deepcopy(eval_net.state_dict())
        if ep == 1 or ep % 20 == 0 or ep == epochs:
            print(f'[CleanTeacher {variant}] ep {ep:03d}/{epochs} elapsed={time.time()-t0:.0f}s best_ep={best_ep} val_MAE={best_val["MAE"]:.4f} val_OBO={best_val["OBO"]:.4f}', flush=True)

    model.load_state_dict(best_state)
    ts = evaluate_full_video(model, test_ds, device, use_tta=False)
    tt = evaluate_full_video(model, test_ds, device, use_tta=True)
    ckpt_p = os.path.join(OUT_DIR, 'clean_retrain', f'CleanTeacher_{variant}_s{seed}.pt')
    os.makedirs(os.path.dirname(ckpt_p), exist_ok=True)
    torch.save({'model': best_state, 'best_ep': best_ep, 'single': ts, 'tta': tt}, ckpt_p)
    res = {
        'variant': variant, 'seed': seed, 'best_ep': best_ep,
        'single_MAE': round(ts['MAE'], 4), 'single_OBO': round(ts['OBO'], 4),
        'tta_MAE': round(tt['MAE'], 4), 'tta_OBO': round(tt['OBO'], 4),
    }
    print(f'[CleanTeacher {variant}] DONE Single MAE={res["single_MAE"]:.4f} OBO={res["single_OBO"]:.4f} | TTA MAE={res["tta_MAE"]:.4f} OBO={res["tta_OBO"]:.4f}', flush=True)
    return res


def main():
    device = torch.device('cuda:0')
    out = {}
    for var in ['STFDLoop_L1', 'Full_L4', 'Unshared_NoStep_L3']:
        out[var] = train_teacher_clean(var, device, seed=42, epochs=120)
        with open(os.path.join(OUT_DIR, 'clean_teachers_summary.json'), 'w') as f:
            json.dump(out, f, indent=2)
    print('=== ALL 3 CLEAN TEACHERS DONE ===', json.dumps(out, indent=2), flush=True)


if __name__ == '__main__':
    main()
