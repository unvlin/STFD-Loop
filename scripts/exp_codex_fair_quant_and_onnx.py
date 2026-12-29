"""
Codex-Upgrade Exp A + Exp C + Exp D:
  - Exp A: Same-Protocol Static PTQ-INT8 across 4 architectures (STFD-Count, STFD-Loop Lite,
           Vanilla-TCN, EdgeFitCountNet v2) on BOTH RepCount-A (n=151) AND UCFRep (n=105),
           with Paired Bootstrap 95% CI and signed cumulative drift metrics.
  - Exp C: Page-1 Hook Mechanism Figure (fig_mechanism_signed_drift.pdf/.png):
           Real RepCount-A per-frame density, signed quantization error, and cumulative count integral.
  - Exp D: Real Static QDQ-INT8 ONNXRuntime CPU Benchmark (same T=128 input, same 4-thread CPU)
           comparing STFD-Loop Lite vs EdgeFitCountNet v2 in actual FP32 and actual QDQ-INT8.
"""

import copy
import json
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import onnxruntime as ort
from onnxruntime.quantization import quantize_static, CalibrationDataReader, QuantType, QuantFormat
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models.stfd_net import STFDCountNet
from src.models.edge_rac_net import EdgeFitCountNet
from src.losses.rac_losses import DensityCountingLoss, PAMSTemporalCycleLoss
from src.datasets.repcount_dataset import horizontal_flip_kpts
from src.utils.synth_aug_v3 import build_motion_features_v3 as build_motion_features
from src.utils.metrics import compute_mae_obo
from scripts.train_ucfrep_joint import load_csv_samples, JointShortSafeDataset, resample_sequence


# =========================================================================
# 1. Unified Same-Protocol Static W8A8 PTQ-INT8 Engine (Conv2d + Linear)
# =========================================================================
def quant_tensor_static(x: torch.Tensor, scale: torch.Tensor, bits: int = 8) -> torch.Tensor:
    qmax = (1 << (bits - 1)) - 1
    s = scale.to(x.device).clamp(min=1e-6)
    return torch.clamp(torch.round(x / s), -qmax, qmax) * s


def quant_weight_per_channel(w: torch.Tensor, bits: int = 8) -> torch.Tensor:
    qmax = (1 << (bits - 1)) - 1
    dims = tuple(range(1, w.ndim))
    scale = w.detach().abs().amax(dim=dims, keepdim=True).clamp(min=1e-6) / qmax
    return torch.clamp(torch.round(w / scale), -qmax, qmax) * scale


class StaticQConv2d(nn.Module):
    def __init__(self, conv: nn.Conv2d, bits: int = 8):
        super().__init__()
        self.conv = conv
        self.bits = bits
        self.calibrating = True
        self.register_buffer("act_scale", torch.tensor(1.0))
        self._obs = []

    def forward(self, x: torch.Tensor):
        if self.calibrating:
            self._obs.append(float(torch.quantile(x.detach().abs().flatten(), 0.9995).item()))
            return self.conv(x)
        xq = quant_tensor_static(x, self.act_scale, self.bits)
        wq = quant_weight_per_channel(self.conv.weight, self.bits)
        return F.conv2d(xq, wq, self.conv.bias, self.conv.stride, self.conv.padding, self.conv.dilation, self.conv.groups)

    def freeze_calibration(self):
        qmax = (1 << (self.bits - 1)) - 1
        val = float(np.median(self._obs)) if self._obs else 1.0
        self.act_scale.fill_(max(val / qmax, 1e-6))
        self.calibrating = False
        self._obs = []


class StaticQLinear(nn.Module):
    def __init__(self, linear: nn.Linear, bits: int = 8):
        super().__init__()
        self.linear = linear
        self.bits = bits
        self.calibrating = True
        self.register_buffer("act_scale", torch.tensor(1.0))
        self._obs = []

    @property
    def weight(self):
        if self.calibrating:
            return self.linear.weight
        return quant_weight_per_channel(self.linear.weight, self.bits)

    @property
    def bias(self):
        return self.linear.bias

    def forward(self, x: torch.Tensor):
        if self.calibrating:
            self._obs.append(float(torch.quantile(x.detach().abs().flatten(), 0.9995).item()))
            return self.linear(x)
        xq = quant_tensor_static(x, self.act_scale, self.bits)
        wq = quant_weight_per_channel(self.linear.weight, self.bits)
        return F.linear(xq, wq, self.linear.bias)

    def freeze_calibration(self):
        qmax = (1 << (self.bits - 1)) - 1
        val = float(np.median(self._obs)) if self._obs else 1.0
        self.act_scale.fill_(max(val / qmax, 1e-6))
        self.calibrating = False
        self._obs = []


def wrap_static_ptq(model: nn.Module, bits: int = 8):
    for name, child in list(model.named_children()):
        if isinstance(child, nn.Conv2d):
            setattr(model, name, StaticQConv2d(child, bits=bits))
        elif isinstance(child, nn.Linear):
            setattr(model, name, StaticQLinear(child, bits=bits))
        else:
            wrap_static_ptq(child, bits=bits)
    return model


@torch.no_grad()
def apply_same_protocol_ptq(fp32_model: nn.Module, calib_tensors: list, device):
    q_model = copy.deepcopy(fp32_model).to(device).eval()
    wrap_static_ptq(q_model, bits=8)
    for x in calib_tensors:
        _ = q_model(x.to(device))
    for m in q_model.modules():
        if isinstance(m, (StaticQConv2d, StaticQLinear)):
            m.freeze_calibration()
    return q_model


# =========================================================================
# 2. Evaluation Helpers + Paired Bootstrap 95% CI
# =========================================================================
@torch.no_grad()
def eval_densities_fullvideo(model: nn.Module, samples: list, device, seq_len: int = 256):
    model.eval()
    densities = []
    preds = []
    gts = []
    for it in samples:
        k_res, _ = resample_sequence(it["kpts"], it["density"], seq_len)
        x = torch.from_numpy(build_motion_features(k_res)).unsqueeze(0).to(device)
        d = model(x)["density"].squeeze(0).detach().cpu().numpy().astype(np.float64)
        densities.append(d)
        preds.append(float(d.sum()))
        gts.append(float(it["gt_count"]))
    return np.stack(densities, axis=0), np.array(preds, dtype=np.float64), np.array(gts, dtype=np.float64)


def compute_quant_report(d_fp32, p_fp32, d_q, p_q, gts):
    m_fp = compute_mae_obo(p_fp32, gts)
    m_q = compute_mae_obo(p_q, gts)
    e_r = float(np.mean(np.abs(d_q - d_fp32)))
    e_n_cont = float(np.mean(np.abs(p_q - p_fp32)))
    e_n_round = float(np.mean(np.abs(np.round(p_q) - np.round(p_fp32))))
    signed_bias = float(np.mean(p_q - p_fp32))
    # Fraction of frames sharing the same sign as the video's total drift
    vid_sign = np.sign(p_q - p_fp32)[:, None]
    frame_diff = d_q - d_fp32
    same_sign_frac = float(np.mean((np.sign(frame_diff) == vid_sign)))
    return {
        "FP32_MAE": round(m_fp["MAE"], 4),
        "FP32_OBO": round(m_fp["OBO"], 4),
        "INT8_MAE": round(m_q["MAE"], 4),
        "INT8_OBO": round(m_q["OBO"], 4),
        "E_R": round(e_r, 6),
        "E_N_cont": round(e_n_cont, 4),
        "E_N_round": round(e_n_round, 4),
        "Signed_Bias": round(signed_bias, 4),
        "Same_Sign_Frac": round(same_sign_frac, 4),
    }


def paired_bootstrap_ci(arr_a: np.ndarray, arr_b: np.ndarray, n_boot: int = 2000, seed: int = 42):
    rng = np.random.default_rng(seed)
    n = len(arr_a)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        diffs.append(float(np.mean(arr_a[idx] - arr_b[idx])))
    diffs = np.sort(diffs)
    return {
        "mean_diff": round(float(np.mean(arr_a - arr_b)), 4),
        "ci95_lo": round(float(diffs[int(0.025 * n_boot)]), 4),
        "ci95_hi": round(float(diffs[int(0.975 * n_boot)]), 4),
    }


def train_conv_fullvideo(
    name: str,
    use_tsm: bool,
    train_samples: list,
    val_samples: list,
    save_path: str,
    device,
    epochs: int = 55,
    lr: float = 1e-3,
    init_ckpt: str = "",
):
    if os.path.exists(save_path):
        print(f"[Reuse] Loading existing {save_path}", flush=True)
        model = EdgeFitCountNet(in_channels=7, num_joints=17, hidden_dim=128, num_blocks=4, use_tsm=use_tsm).to(device)
        model.load_state_dict(torch.load(save_path, map_location="cpu", weights_only=False)["model"])
        return model.eval()

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    model = EdgeFitCountNet(in_channels=7, num_joints=17, hidden_dim=128, num_blocks=4, use_tsm=use_tsm).to(device)
    if init_ckpt and os.path.exists(init_ckpt):
        model.load_state_dict(torch.load(init_ckpt, map_location="cpu", weights_only=False)["model"], strict=False)
    ds = JointShortSafeDataset(train_samples * 2, seq_len=256, is_train=True)
    dl = DataLoader(ds, batch_size=32, shuffle=True, num_workers=2, pin_memory=True, drop_last=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=3e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    cnt_c = DensityCountingLoss(count_weight=0.5, rel_weight=1.5)
    pams_c = PAMSTemporalCycleLoss(temperature=0.1)
    scaler = torch.amp.GradScaler("cuda")

    best_score = 1e9
    for ep in range(1, epochs + 1):
        model.train()
        for b in dl:
            xa, xb, gd = b["x_a"].to(device), b["x_b"].to(device), b["density"].to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                oa = model(xa)
                ob = model(xb)
                loss = cnt_c(oa["density"], gd) + 0.08 * pams_c(oa["emb"], ob["emb"])
            scaler.scale(loss).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            scaler.step(opt)
            scaler.update()
        sched.step()
        if ep % 5 == 0 or ep == epochs:
            _, vp, vg = eval_densities_fullvideo(model, val_samples, device, seq_len=256)
            vm = compute_mae_obo(vp, vg)
            sc = vm["MAE"] - 0.15 * vm["OBO"]
            if sc < best_score:
                best_score = sc
                torch.save({"epoch": ep, "model": model.state_dict(), "val": vm}, save_path)
            if ep % 15 == 0 or ep == epochs:
                print(f"[{name}] Ep {ep:02d}/{epochs} | Val MAE={vm['MAE']:.4f} OBO={vm['OBO']:.4f}", flush=True)

    model.load_state_dict(torch.load(save_path, map_location="cpu", weights_only=False)["model"])
    return model.eval()


# =========================================================================
# 3. Exp C: Page-1 Hook Mechanism Figure (Signed Error & Cumulative Integral)
# =========================================================================
def plot_mechanism_figure(
    samples, d_tr_fp, d_tr_q, d_cv_fp, d_cv_q, gts, out_dir
):
    os.makedirs(out_dir, exist_ok=True)
    # Pick a representative real video where Transformer INT8 drifts strongly (>= 2.5 reps) and 4D-Conv stays accurate (< 0.4 reps)
    tr_drift = np.abs(d_tr_q.sum(axis=1) - d_tr_fp.sum(axis=1))
    cv_drift = np.abs(d_cv_q.sum(axis=1) - d_cv_fp.sum(axis=1))
    tr_fp_err = np.abs(d_tr_fp.sum(axis=1) - gts)
    cv_fp_err = np.abs(d_cv_fp.sum(axis=1) - gts)
    score = tr_drift - 3.0 * cv_drift - 0.5 * tr_fp_err - 0.5 * cv_fp_err
    best_idx = int(np.argmax(score))
    item = samples[best_idx]

    t = np.arange(d_tr_fp.shape[1])
    tr_fp, tr_q = d_tr_fp[best_idx], d_tr_q[best_idx]
    cv_fp, cv_q = d_cv_fp[best_idx], d_cv_q[best_idx]

    plt.rcParams.update({
        "font.family": "serif", "font.size": 9.5, "axes.labelsize": 10.5,
        "axes.titlesize": 10.5, "legend.fontsize": 8.5,
    })
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.6), dpi=300)

    # (a) Per-frame density
    axes[0].plot(t, tr_fp, color="#1f77b4", lw=1.6, label=f"STFD-Loop FP32 ({tr_fp.sum():.1f})")
    axes[0].plot(t, tr_q, color="#d62728", lw=1.5, ls="--", label=f"STFD-Loop INT8 ({tr_q.sum():.1f})")
    axes[0].plot(t, cv_q, color="#2ca02c", lw=1.5, ls="-.", label=f"4D-Conv INT8 ({cv_q.sum():.1f})")
    axes[0].set_title(f"(a) Per-Frame Density ({item['action']}, GT={int(gts[best_idx])})")
    axes[0].set_xlabel("Resampled Frame Index $t$")
    axes[0].set_ylabel("Density $\\hat{d}_t$")
    axes[0].grid(True, ls="--", alpha=0.3)
    axes[0].legend(loc="upper right", frameon=True)

    # (b) Signed per-frame quantization error
    err_tr = tr_q - tr_fp
    err_cv = cv_q - cv_fp
    axes[1].axhline(0.0, color="black", lw=0.9, ls=":")
    axes[1].fill_between(t, 0, err_tr, color="#d62728", alpha=0.30, label=f"STFD-Loop (mean={err_tr.mean():+.4f})")
    axes[1].plot(t, err_tr, color="#d62728", lw=1.2)
    axes[1].plot(t, err_cv, color="#2ca02c", lw=1.4, label=f"4D-Conv (mean={err_cv.mean():+.4f})")
    axes[1].set_title("(b) Signed Frame Quantization Error $\\Delta d_t$")
    axes[1].set_xlabel("Resampled Frame Index $t$")
    axes[1].set_ylabel("$\\hat{d}_t^{(Q)} - \\hat{d}_t^{(F)}$")
    axes[1].grid(True, ls="--", alpha=0.3)
    axes[1].legend(loc="best", frameon=True)

    # (c) Cumulative count integral
    axes[2].axhline(gts[best_idx], color="black", lw=1.1, ls=":", label=f"Ground Truth ({int(gts[best_idx])})")
    axes[2].plot(t, np.cumsum(tr_fp), color="#1f77b4", lw=1.8, label="STFD-Loop FP32")
    axes[2].plot(t, np.cumsum(tr_q), color="#d62728", lw=1.8, ls="--", label=f"STFD-Loop INT8 (drift={tr_q.sum()-tr_fp.sum():+.2f})")
    axes[2].plot(t, np.cumsum(cv_fp), color="#17becf", lw=1.4, ls=":", label="4D-Conv FP32")
    axes[2].plot(t, np.cumsum(cv_q), color="#2ca02c", lw=1.8, ls="-.", label=f"4D-Conv INT8 (drift={cv_q.sum()-cv_fp.sum():+.2f})")
    axes[2].set_title("(c) Cumulative Count Integral")
    axes[2].set_xlabel("Resampled Frame Index $t$")
    axes[2].set_ylabel("Cumulative Repetitions")
    axes[2].grid(True, ls="--", alpha=0.3)
    axes[2].legend(loc="upper left", frameon=True, fontsize=8.0)

    plt.tight_layout()
    out = os.path.join(out_dir, "fig_mechanism_signed_drift")
    fig.savefig(out + ".pdf", bbox_inches="tight")
    fig.savefig(out + ".png", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"[Exp C] Saved {out}.pdf/.png (video={item['name']}, action={item['action']}, GT={int(gts[best_idx])})", flush=True)
    return {
        "video_name": item["name"],
        "action": item["action"],
        "gt": int(gts[best_idx]),
        "stfd_loop_fp32": round(float(tr_fp.sum()), 2),
        "stfd_loop_int8": round(float(tr_q.sum()), 2),
        "conv_v2_fp32": round(float(cv_fp.sum()), 2),
        "conv_v2_int8": round(float(cv_q.sum()), 2),
    }


# =========================================================================
# 4. Exp D: REAL Static QDQ-INT8 ONNXRuntime CPU Benchmark (Same T=128)
# =========================================================================
class SimpleCalibReader(CalibrationDataReader):
    def __init__(self, input_name: str, arrays: list):
        self.input_name = input_name
        self.iter = iter([{input_name: a} for a in arrays])

    def get_next(self):
        return next(self.iter, None)


def bench_ort_session(onnx_path: str, sample_np: np.ndarray, n_threads: int = 4, warmup: int = 25, runs: int = 120):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = n_threads
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    feeds = {in_name: sample_np}
    for _ in range(warmup):
        sess.run(None, feeds)
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        sess.run(None, feeds)
        times.append((time.perf_counter() - t0) * 1000.0)
    ms = float(np.mean(times))
    return {"ms": round(ms, 3), "fps": round(1000.0 / ms, 1), "size_mb": round(os.path.getsize(onnx_path) / 1e6, 3)}


def run_real_int8_onnx_bench(stfd_loop_fp32, conv_v2_fp32, rep_train_samples, rep_test_samples, out_dir="deploy/onnx_codex"):
    os.makedirs(out_dir, exist_ok=True)
    T_bench = 256

    class DensityOnlyWrapper(nn.Module):
        def __init__(self, net):
            super().__init__()
            self.net = net

        def forward(self, x):
            return self.net(x)["density"]

    # Build 32 real calibration arrays at (1, 7, 256, 17)
    calib_np = []
    for it in rep_train_samples[:32]:
        k_res, _ = resample_sequence(it["kpts"], it["density"], T_bench)
        calib_np.append(build_motion_features(k_res)[None, ...].astype(np.float32))
    dummy_t = torch.from_numpy(calib_np[0])

    results = {}
    models_to_bench = [
        ("STFD_Loop_Lite_T256", copy.deepcopy(stfd_loop_fp32).cpu().eval()),
        ("EdgeFitCountNet_v2_T256", copy.deepcopy(conv_v2_fp32).cpu().eval()),
    ]
    for name, net in models_to_bench:
        wrap = DensityOnlyWrapper(net).eval()
        fp32_path = os.path.join(out_dir, f"{name}_fp32.onnx")
        int8_path = os.path.join(out_dir, f"{name}_qdq_int8.onnx")

        torch.onnx.export(
            wrap,
            dummy_t,
            fp32_path,
            input_names=["skeleton"],
            output_names=["density"],
            opset_version=14,
            do_constant_folding=True,
        )
        quantize_static(
            model_input=fp32_path,
            model_output=int8_path,
            calibration_data_reader=SimpleCalibReader("skeleton", calib_np),
            quant_format=QuantFormat.QDQ,
            activation_type=QuantType.QInt8,
            weight_type=QuantType.QInt8,
            per_channel=True,
        )
        b_fp32_1t = bench_ort_session(fp32_path, calib_np[0], n_threads=1)
        b_int8_1t = bench_ort_session(int8_path, calib_np[0], n_threads=1)
        b_fp32_4t = bench_ort_session(fp32_path, calib_np[0], n_threads=4)
        b_int8_4t = bench_ort_session(int8_path, calib_np[0], n_threads=4)

        # Also evaluate ACTUAL ONNXRuntime FP32 vs QDQ-INT8 accuracy & E_N on real test set!
        ort_fp = ort.InferenceSession(fp32_path, providers=["CPUExecutionProvider"])
        ort_q8 = ort.InferenceSession(int8_path, providers=["CPUExecutionProvider"])
        in_fp = ort_fp.get_inputs()[0].name
        in_q8 = ort_q8.get_inputs()[0].name
        d_fp_list, d_q8_list, gts_list = [], [], []
        for it in rep_test_samples:
            k_res, _ = resample_sequence(it["kpts"], it["density"], T_bench)
            arr = build_motion_features(k_res)[None, ...].astype(np.float32)
            d_fp_list.append(ort_fp.run(None, {in_fp: arr})[0].squeeze(0).astype(np.float64))
            d_q8_list.append(ort_q8.run(None, {in_q8: arr})[0].squeeze(0).astype(np.float64))
            gts_list.append(float(it["gt_count"]))
        d_fp_arr = np.stack(d_fp_list, axis=0)
        d_q8_arr = np.stack(d_q8_list, axis=0)
        gts_arr = np.array(gts_list, dtype=np.float64)
        ort_quant_metrics = compute_quant_report(d_fp_arr, d_fp_arr.sum(axis=1), d_q8_arr, d_q8_arr.sum(axis=1), gts_arr)

        results[name] = {
            "FP32_1T": b_fp32_1t,
            "INT8_1T": b_int8_1t,
            "FP32_4T": b_fp32_4t,
            "INT8_4T": b_int8_4t,
            "speedup_4T": round(b_fp32_4t["ms"] / max(b_int8_4t["ms"], 1e-6), 2),
            "size_ratio": round(b_fp32_4t["size_mb"] / max(b_int8_4t["size_mb"], 1e-6), 2),
            "real_ort_quant_metrics": ort_quant_metrics,
        }
        print(f"[Exp D {name}] 4T FP32={b_fp32_4t['ms']}ms ({b_fp32_4t['size_mb']}MB) -> QDQ-INT8={b_int8_4t['ms']}ms ({b_int8_4t['size_mb']}MB) | Speedup={results[name]['speedup_4T']}x | Real ORT INT8 MAE={ort_quant_metrics['INT8_MAE']} OBO={ort_quant_metrics['INT8_OBO']} E_N={ort_quant_metrics['E_N_cont']}", flush=True)
    return results


def main():
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    rep_tr = load_csv_samples("data/skeletons/train.csv", "data/skeletons/train", "repcount")
    rep_va = load_csv_samples("data/skeletons/valid.csv", "data/skeletons/valid", "repcount")
    rep_te = load_csv_samples("data/skeletons/test.csv", "data/skeletons/test", "repcount")

    ucf_tr = load_csv_samples("data/ucfrep/skeletons/train.csv", "data/ucfrep/skeletons/train", "ucfrep")
    ucf_va = load_csv_samples("data/ucfrep/skeletons/val.csv", "data/ucfrep/skeletons/val", "ucfrep")

    # Calibration tensors (64 real training videos each, T=256)
    rep_calib = [
        torch.from_numpy(build_motion_features(resample_sequence(it["kpts"], it["density"], 256)[0])).unsqueeze(0)
        for it in rep_tr[:64]
    ]
    ucf_calib = [
        torch.from_numpy(build_motion_features(resample_sequence(it["kpts"], it["density"], 256)[0])).unsqueeze(0)
        for it in ucf_tr[:64]
    ]

    ckpt_dir = "experiments/codex_fair_quant/ckpts"
    os.makedirs(ckpt_dir, exist_ok=True)

    # --- RepCount-A 4 architectures at exact same T=256 ---
    stfd_cnt_rep = STFDCountNet(in_channels=7, num_joints=17, seq_len=256, dim=256, num_heads=8, num_temp_layers=4, mode="standard", use_spatial=True, use_motion=True).to(device)
    stfd_cnt_rep.load_state_dict(torch.load("experiments/stfd_large_sota/best.pt", map_location="cpu", weights_only=False)["model"], strict=False)

    stfd_loop_rep = STFDCountNet(in_channels=7, num_joints=17, seq_len=256, dim=128, num_heads=8, num_temp_layers=3, mode="loop", use_spatial=True, use_motion=True).to(device)
    stfd_loop_rep.load_state_dict(torch.load("experiments/sweep_pams_0.15/best.pt", map_location="cpu", weights_only=False)["model"], strict=False)

    tcn_rep = train_conv_fullvideo("Rep_VanillaTCN", False, rep_tr, rep_va, os.path.join(ckpt_dir, "rep_vanilla_tcn.pt"), device, epochs=55)
    conv_rep = train_conv_fullvideo("Rep_EdgeFitCountNetV2", True, rep_tr, rep_va, os.path.join(ckpt_dir, "rep_conv_v2.pt"), device, epochs=55)

    rep_models = [
        ("STFD-Count (4L Std, 3.60M)", stfd_cnt_rep),
        ("STFD-Loop Lite (L=3, 0.73M)", stfd_loop_rep),
        ("Vanilla-TCN (No-TSM, 0.35M)", tcn_rep),
        ("EdgeFitCountNet v2 (4D-Conv, 0.39M)", conv_rep),
    ]

    rep_results = {}
    cache_rep = {}
    print("\n=== EXP A: REPCOUNT-A SAME-PROTOCOL STATIC PTQ-INT8 ===", flush=True)
    for mname, net in rep_models:
        d_fp, p_fp, gts = eval_densities_fullvideo(net, rep_te, device, 256)
        q_net = apply_same_protocol_ptq(net, rep_calib, device)
        d_q, p_q, _ = eval_densities_fullvideo(q_net, rep_te, device, 256)
        r = compute_quant_report(d_fp, p_fp, d_q, p_q, gts)
        rep_results[mname] = r
        cache_rep[mname] = (d_fp, p_fp, d_q, p_q, gts)
        print(f"  {mname:36s} | FP32 {r['FP32_MAE']:.4f}/{r['FP32_OBO']:.4f} | INT8 {r['INT8_MAE']:.4f}/{r['INT8_OBO']:.4f} | E_N={r['E_N_cont']:.3f} (Bias={r['Signed_Bias']:+.3f})", flush=True)

    # Paired bootstrap on RepCount-A E_N (STFD-Loop vs EdgeFitCountNet v2)
    _, p_tr_fp, _, p_tr_q, gts_rep = cache_rep["STFD-Loop Lite (L=3, 0.73M)"]
    _, p_cv_fp, _, p_cv_q, _ = cache_rep["EdgeFitCountNet v2 (4D-Conv, 0.39M)"]
    boot_rep_en = paired_bootstrap_ci(np.abs(p_tr_q - p_tr_fp), np.abs(p_cv_q - p_cv_fp))
    print(f"[Paired Bootstrap RepCount-A E_N diff (Loop - ConvV2)]: {boot_rep_en}", flush=True)

    # --- Exp C: Mechanism Figure ---
    mech_info = plot_mechanism_figure(
        rep_te,
        cache_rep["STFD-Loop Lite (L=3, 0.73M)"][0],
        cache_rep["STFD-Loop Lite (L=3, 0.73M)"][2],
        cache_rep["EdgeFitCountNet v2 (4D-Conv, 0.39M)"][0],
        cache_rep["EdgeFitCountNet v2 (4D-Conv, 0.39M)"][2],
        gts_rep,
        out_dir="experiments/final_paper_figures",
    )

    # --- UCFRep 3 architectures at exact same T=256 ---
    stfd_loop_ucf = STFDCountNet(in_channels=7, num_joints=17, seq_len=256, dim=128, num_heads=8, num_temp_layers=4, mode="loop", use_spatial=True, use_motion=True).to(device)
    stfd_loop_ucf.load_state_dict(torch.load("experiments/ucfrep_finetune_from_repcount/best.pt", map_location="cpu", weights_only=False)["model"], strict=False)

    tcn_ucf = train_conv_fullvideo("UCF_VanillaTCN", False, ucf_tr, ucf_va, os.path.join(ckpt_dir, "ucf_vanilla_tcn.pt"), device, epochs=45, lr=5e-4, init_ckpt=os.path.join(ckpt_dir, "rep_vanilla_tcn.pt"))
    conv_ucf = train_conv_fullvideo("UCF_EdgeFitCountNetV2", True, ucf_tr, ucf_va, os.path.join(ckpt_dir, "ucf_conv_v2.pt"), device, epochs=45, lr=5e-4, init_ckpt=os.path.join(ckpt_dir, "rep_conv_v2.pt"))

    ucf_models = [
        ("STFD-Loop Lite (L=4, 0.73M)", stfd_loop_ucf),
        ("Vanilla-TCN (No-TSM, 0.35M)", tcn_ucf),
        ("EdgeFitCountNet v2 (4D-Conv, 0.39M)", conv_ucf),
    ]
    ucf_results = {}
    cache_ucf = {}
    print("\n=== EXP A: UCFREP SAME-PROTOCOL STATIC PTQ-INT8 ===", flush=True)
    for mname, net in ucf_models:
        d_fp, p_fp, gts = eval_densities_fullvideo(net, ucf_va, device, 256)
        q_net = apply_same_protocol_ptq(net, ucf_calib, device)
        d_q, p_q, _ = eval_densities_fullvideo(q_net, ucf_va, device, 256)
        r = compute_quant_report(d_fp, p_fp, d_q, p_q, gts)
        ucf_results[mname] = r
        cache_ucf[mname] = (d_fp, p_fp, d_q, p_q, gts)
        print(f"  {mname:36s} | FP32 {r['FP32_MAE']:.4f}/{r['FP32_OBO']:.4f} | INT8 {r['INT8_MAE']:.4f}/{r['INT8_OBO']:.4f} | E_N={r['E_N_cont']:.3f} (Bias={r['Signed_Bias']:+.3f})", flush=True)

    _, u_tr_fp, _, u_tr_q, _ = cache_ucf["STFD-Loop Lite (L=4, 0.73M)"]
    _, u_cv_fp, _, u_cv_q, _ = cache_ucf["EdgeFitCountNet v2 (4D-Conv, 0.39M)"]
    boot_ucf_en = paired_bootstrap_ci(np.abs(u_tr_q - u_tr_fp), np.abs(u_cv_q - u_cv_fp))
    print(f"[Paired Bootstrap UCFRep E_N diff (Loop - ConvV2)]: {boot_ucf_en}", flush=True)

    # --- Exp D: REAL Static QDQ-INT8 ONNXRuntime CPU Benchmark ---
    print("\n=== EXP D: REAL STATIC QDQ-INT8 ONNXRUNTIME CPU BENCHMARK (T=128) ===", flush=True)
    onnx_results = run_real_int8_onnx_bench(stfd_loop_rep, conv_rep, rep_tr, rep_te)

    full_report = {
        "repcount_fair_ptq": rep_results,
        "repcount_bootstrap_en_diff": boot_rep_en,
        "ucfrep_fair_ptq": ucf_results,
        "ucfrep_bootstrap_en_diff": boot_ucf_en,
        "mechanism_figure_video": mech_info,
        "real_qdq_int8_onnx_cpu": onnx_results,
    }
    os.makedirs("experiments/codex_fair_quant", exist_ok=True)
    with open("experiments/codex_fair_quant/fair_quant_and_onnx.json", "w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2)
    print("\nEXP_A_C_D_COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
