import os, sys, json, time, copy, math, argparse, random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import onnxruntime as ort
from onnxruntime.quantization import quantize_static, CalibrationDataReader, QuantFormat, QuantType

sys.path.insert(0, '/opt/data/bs/EdgeFitCount')
from src.models.stfd_net import STFDCountNet, LoopTemporalEncoder
from src.losses.rac_losses import DensityCountingLoss, PAMSTemporalCycleLoss
from src.utils.metrics import compute_mae_obo
from scripts.train_stfd_sota import FullVideoRepCountDataset, evaluate_full_video, update_ema


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class FlexibleLoopEncoder(nn.Module):
    def __init__(self, dim: int, num_heads: int = 8, num_loops: int = 3, dropout: float = 0.15,
                 share_weights: bool = True, use_step_emb: bool = True):
        super().__init__()
        self.num_loops = num_loops
        self.share_weights = share_weights
        self.use_step_emb = use_step_emb
        def make_block():
            return nn.TransformerEncoderLayer(
                d_model=dim, nhead=num_heads, dim_feedforward=dim * 2,
                dropout=dropout, activation='gelu', batch_first=True, norm_first=True
            )
        if share_weights:
            self.shared_block = make_block()
        else:
            self.blocks = nn.ModuleList([make_block() for _ in range(num_loops)])
        if use_step_emb:
            self.loop_embed = nn.Embedding(num_loops, dim)
        self.mem_gate = nn.Sequential(nn.Linear(dim * 2, dim), nn.Sigmoid())
        self.conf_head = nn.Sequential(nn.Linear(dim, 1), nn.Sigmoid())
        self.norm = nn.LayerNorm(dim)

    def forward(self, f_seq: torch.Tensor) -> tuple:
        memory = f_seq
        loop_confs = []
        for step in range(self.num_loops):
            inp = memory + self.loop_embed.weight[step].view(1, 1, -1) if self.use_step_emb else memory
            blk = self.shared_block if self.share_weights else self.blocks[step]
            updated = blk(inp)
            gate = self.mem_gate(torch.cat([memory, updated], dim=-1))
            memory = memory + gate * (updated - memory)
            conf = self.conf_head(memory.mean(dim=1))
            loop_confs.append(conf)
        return self.norm(memory), torch.cat(loop_confs, dim=-1)


class DensityWrapper(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net
    def forward(self, x):
        return self.net(x)['density']


class ListCalibReader(CalibrationDataReader):
    def __init__(self, xs, input_name='x'):
        self.it = iter([{input_name: x[None, ...].astype(np.float32)} for x in xs])
    def get_next(self):
        return next(self.it, None)


def build_variant(name: str):
    if name == 'Unshared_NoStep_L3':
        return STFDCountNet(in_channels=7, num_joints=17, seq_len=256, dim=128, num_heads=8,
                            num_temp_layers=3, mode='stfd', use_spatial=True, use_motion=True)
    elif name == 'Unshared_PlusStep_L3':
        m = STFDCountNet(in_channels=7, num_joints=17, seq_len=256, dim=128, num_heads=8,
                         num_temp_layers=3, mode='loop', use_spatial=True, use_motion=True)
        m.temp_enc = FlexibleLoopEncoder(dim=128, num_heads=8, num_loops=3, share_weights=False, use_step_emb=True)
        return m
    elif name == 'Shared_NoStep_L3':
        m = STFDCountNet(in_channels=7, num_joints=17, seq_len=256, dim=128, num_heads=8,
                         num_temp_layers=3, mode='loop', use_spatial=True, use_motion=True)
        m.temp_enc = FlexibleLoopEncoder(dim=128, num_heads=8, num_loops=3, share_weights=True, use_step_emb=False)
        return m
    elif name.startswith('STFDLoop_L'):
        L = int(name.split('_L')[1])
        return STFDCountNet(in_channels=7, num_joints=17, seq_len=256, dim=128, num_heads=8,
                            num_temp_layers=L, mode='loop', use_spatial=True, use_motion=True)
    else:
        raise ValueError(name)


def run_ort_qdq_eval(model_cpu, calib_xs, test_xs, test_gts, tmp_dir, tag):
    os.makedirs(tmp_dir, exist_ok=True)
    fp32_path = os.path.join(tmp_dir, f'{tag}_fp32.onnx')
    qdq_path = os.path.join(tmp_dir, f'{tag}_qdq.onnx')
    wrapper = DensityWrapper(model_cpu).eval()
    dummy = torch.randn(1, 7, 256, 17)
    torch.onnx.export(wrapper, dummy, fp32_path, input_names=['x'], output_names=['density'],
                      opset_version=14, do_constant_folding=True)
    quantize_static(
        model_input=fp32_path,
        model_output=qdq_path,
        calibration_data_reader=ListCalibReader(calib_xs, 'x'),
        quant_format=QuantFormat.QDQ,
        per_channel=True,
        weight_type=QuantType.QInt8,
        activation_type=QuantType.QInt8,
    )
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess_f = ort.InferenceSession(fp32_path, so, providers=['CPUExecutionProvider'])
    sess_q = ort.InferenceSession(qdq_path, so, providers=['CPUExecutionProvider'])

    fp_dens, q_dens = [], []
    for x in test_xs:
        inp = {'x': x[None, ...].astype(np.float32)}
        df = sess_f.run(None, inp)[0][0]
        dq = sess_q.run(None, inp)[0][0]
        fp_dens.append(df)
        q_dens.append(dq)
    fp_dens = np.stack(fp_dens, axis=0)
    q_dens = np.stack(q_dens, axis=0)
    fp_counts = fp_dens.sum(axis=1)
    q_counts = q_dens.sum(axis=1)

    m_fp = compute_mae_obo(fp_counts.tolist(), test_gts)
    m_q = compute_mae_obo(q_counts.tolist(), test_gts)
    e_r = float(np.mean(np.abs(q_dens - fp_dens)))
    e_n = float(np.mean(np.abs(q_counts - fp_counts)))
    b_s = float(np.mean(q_counts - fp_counts))
    rho = float(e_n / (256.0 * e_r)) if e_r > 0 else 0.0
    return {
        'fp32_ort_mae': float(m_fp['MAE']), 'fp32_ort_obo': float(m_fp['OBO']),
        'qdq_mae': float(m_q['MAE']), 'qdq_obo': float(m_q['OBO']),
        'E_R': e_r, 'E_N': e_n, 'B_signed': b_s, 'rho': rho,
        'onnx_fp32_mb': round(os.path.getsize(fp32_path) / (1024*1024), 4),
        'onnx_qdq_mb': round(os.path.getsize(qdq_path) / (1024*1024), 4),
    }


def train_and_eval(name, train_ds, val_ds, test_ds, calib_xs, test_xs, test_gts, device, out_dir, seed=42, epochs=120):
    t0 = time.time()
    seed_everything(seed)
    model = build_variant(name).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    ema_model = copy.deepcopy(model)
    train_loader = DataLoader(train_ds, batch_size=24, shuffle=True, num_workers=2, pin_memory=True, drop_last=True)
    cnt_criterion = DensityCountingLoss(count_weight=0.5, rel_weight=1.5)
    pams_criterion = PAMSTemporalCycleLoss(temperature=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=3e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler('cuda')

    best_score = 1e9
    best_state = None
    best_val = None
    best_ep = 0

    for epoch in range(1, epochs + 1):
        model.train()
        for batch in train_loader:
            x_a = batch['x_a'].to(device, non_blocking=True)
            x_b = batch['x_b'].to(device, non_blocking=True)
            gt_d = batch['density'].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda'):
                out_a = model(x_a)
                out_b = model(x_b)
                loss = cnt_criterion(out_a['density'], gt_d) + 0.15 * pams_criterion(out_a['emb'], out_b['emb'])
            scaler.scale(loss).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            scaler.step(optimizer)
            scaler.update()
            update_ema(ema_model, model, decay=0.992)
        scheduler.step()
        eval_net = ema_model if epoch >= 15 else model
        val_m = evaluate_full_video(eval_net, val_ds, device, use_tta=False)
        score = val_m['MAE'] - 0.12 * val_m['OBO']
        if score < best_score:
            best_score = score
            best_val = val_m
            best_ep = epoch
            best_state = copy.deepcopy(eval_net.state_dict())

    model.load_state_dict(best_state)
    ckpt_path = os.path.join(out_dir, f'{name}_best.pt')
    torch.save({'model': best_state, 'val': best_val, 'epoch': best_ep, 'params': n_params}, ckpt_path)
    test_single = evaluate_full_video(model, test_ds, device, use_tta=False)
    test_tta = evaluate_full_video(model, test_ds, device, use_tta=True)

    model_cpu = build_variant(name).cpu()
    model_cpu.load_state_dict(best_state)
    qdq_res = run_ort_qdq_eval(model_cpu, calib_xs, test_xs, test_gts, os.path.join(out_dir, 'onnx'), name)

    res = {
        'name': name, 'params': int(n_params), 'params_m': round(n_params / 1e6, 4),
        'best_epoch': best_ep, 'val_single': best_val,
        'test_single': test_single, 'test_tta': test_tta,
        'qdq': qdq_res, 'elapsed_s': round(time.time() - t0, 1),
    }
    print(f'[{name}] params={res["params_m"]:.3f}M | FP32 single={test_single["MAE"]:.4f}/{test_single["OBO"]*100:.2f}% | '
          f'TTA={test_tta["MAE"]:.4f}/{test_tta["OBO"]*100:.2f}% | '
          f'QDQ={qdq_res["qdq_mae"]:.4f}/{qdq_res["qdq_obo"]*100:.2f}% | E_N={qdq_res["E_N"]:.4f} | rho={qdq_res["rho"]:.3f} ({res["elapsed_s"]}s)', flush=True)
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--part', type=int, required=True, choices=[0, 1])
    parser.add_argument('--epochs', type=int, default=120)
    args = parser.parse_args()

    device = torch.device('cuda')
    out_dir = '/opt/data/bs/EdgeFitCount/experiments/loop_controlled_ablation'
    os.makedirs(out_dir, exist_ok=True)

    train_ds = FullVideoRepCountDataset('data/skeletons/train.csv', 'data/skeletons/train', seq_len=256, samples_per_video=4, is_train=True)
    train_eval_ds = FullVideoRepCountDataset('data/skeletons/train.csv', 'data/skeletons/train', seq_len=256, is_train=False)
    val_ds = FullVideoRepCountDataset('data/skeletons/valid.csv', 'data/skeletons/valid', seq_len=256, is_train=False)
    test_ds = FullVideoRepCountDataset('data/skeletons/test.csv', 'data/skeletons/test', seq_len=256, is_train=False)

    calib_xs = [train_eval_ds[i]['x'].numpy() for i in range(32)]
    test_xs = [test_ds[i]['x'].numpy() for i in range(len(test_ds))]
    test_gts = [float(test_ds[i]['gt_count']) for i in range(len(test_ds))]

    if args.part == 0:
        variants = ['Unshared_NoStep_L3', 'Unshared_PlusStep_L3', 'Shared_NoStep_L3', 'STFDLoop_L3']
    else:
        variants = ['STFDLoop_L1', 'STFDLoop_L2', 'STFDLoop_L4', 'STFDLoop_L6']

    results = {}
    for v in variants:
        results[v] = train_and_eval(v, train_ds, val_ds, test_ds, calib_xs, test_xs, test_gts, device, out_dir, seed=42, epochs=args.epochs)

    out_json = os.path.join(out_dir, f'loop_ablation_part{args.part}.json')
    with open(out_json, 'w') as f:
        json.dump(results, f, indent=2)
    print('SAVED:', out_json, flush=True)


if __name__ == '__main__':
    main()
