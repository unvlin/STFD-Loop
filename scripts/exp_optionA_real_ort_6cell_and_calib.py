"""
Option A: Ultimate P1 Upgrade (~7 min on dual RTX 4090):
  1. Same-Student (EdgeFitCountNet v2, 0.391M, T=256) 3x2 Six-Cell Matrix across 3 Seeds (42, 102, 202)
     evaluated under 100% REAL ONNX Runtime Static QDQ-INT8 (EXACT same 32-clip calibration as Table 2!).
     Saves all 9 checkpoints + per-seed FP32 & real QDQ-INT8 MAE, OBO, E_R, E_N, Signed_Bias.
  2. Calibration-Set Sensitivity across 3 Disjoint 32-Clip Sets (clips 0..31, 32..63, 64..95)
     on BOTH RepCount-A (n=151) AND UCFRep (n=105) for STFD-Loop vs EdgeFitCountNet v2.
"""

import argparse
import json
import os
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import onnxruntime as ort
from onnxruntime.quantization import quantize_static, QuantType, QuantFormat

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models.stfd_net import STFDCountNet
from src.models.edge_rac_net import EdgeFitCountNet
from src.losses.rac_losses import DensityCountingLoss, PAMSTemporalCycleLoss
from src.utils.synth_aug_v3 import build_motion_features_v3 as build_motion_features
from src.utils.metrics import compute_mae_obo
from scripts.train_ucfrep_joint import load_csv_samples, JointShortSafeDataset, resample_sequence
from scripts.exp_codex_fair_quant_and_onnx import compute_quant_report, eval_densities_fullvideo, SimpleCalibReader


class DensityOnly(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return self.net(x)["density"]


def compute_tsm(emb: torch.Tensor) -> torch.Tensor:
    z = F.normalize(emb, dim=-1)
    return torch.bmm(z, z.transpose(1, 2))


def make_calib(samples, start=0, n=32):
    return [
        build_motion_features(resample_sequence(x["kpts"], x["density"], 256)[0])[None, ...].astype(np.float32)
        for x in samples[start : start + n]
    ]


def eval_ort_pair(fp_p, q8_p, samples):
    sf = ort.InferenceSession(fp_p, providers=["CPUExecutionProvider"])
    sq = ort.InferenceSession(q8_p, providers=["CPUExecutionProvider"])
    inf, inq = sf.get_inputs()[0].name, sq.get_inputs()[0].name
    dfp, dq8, gts = [], [], []
    for it in samples:
        k_res, _ = resample_sequence(it["kpts"], it["density"], 256)
        arr = build_motion_features(k_res)[None, ...].astype(np.float32)
        dfp.append(sf.run(None, {inf: arr})[0].squeeze(0).astype(np.float64))
        dq8.append(sq.run(None, {inq: arr})[0].squeeze(0).astype(np.float64))
        gts.append(float(it["gt_count"]))
    dfp_a, dq8_a, gts_a = np.stack(dfp), np.stack(dq8), np.array(gts)
    rep = compute_quant_report(dfp_a, dfp_a.sum(1), dq8_a, dq8_a.sum(1), gts_a)
    rep["rho"] = round(rep["E_N_cont"] / max(256.0 * rep["E_R"], 1e-9), 4)
    return rep


def train_and_ort_eval(regime, seed, teacher, rep_tr, rep_va, rep_te, rep_calib, device, out_dir, epochs=45):
    ckpt_path = os.path.join(out_dir, "ckpts", f"{regime}_s{seed}.pt")
    os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "onnx"), exist_ok=True)

    student = EdgeFitCountNet(in_channels=7, num_joints=17, hidden_dim=128, num_blocks=4, use_tsm=True).to(device)
    if os.path.exists(ckpt_path):
        print(f"[Reuse] {ckpt_path}", flush=True)
        student.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=False)["model"])
    else:
        torch.manual_seed(seed)
        np.random.seed(seed)
        ds = JointShortSafeDataset(rep_tr * 2, seq_len=256, is_train=True)
        dl = DataLoader(ds, batch_size=32, shuffle=True, num_workers=2, pin_memory=True, drop_last=True)
        opt = torch.optim.AdamW(student.parameters(), lr=1e-3, weight_decay=3e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
        cnt_c = DensityCountingLoss(count_weight=0.5, rel_weight=1.5)
        pams_c = PAMSTemporalCycleLoss(temperature=0.1)
        scaler = torch.amp.GradScaler("cuda")

        best_score = 1e9
        best_state = None
        for ep in range(1, epochs + 1):
            student.train()
            for b in dl:
                xa, xb, gd = b["x_a"].to(device), b["x_b"].to(device), b["density"].to(device)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda"):
                    os_a = student(xa)
                    os_b = student(xb)
                    loss = cnt_c(os_a["density"], gd) + 0.08 * pams_c(os_a["emb"], os_b["emb"])
                    if regime in ("Unweighted_KD", "Weighted_Periodic_KD"):
                        with torch.no_grad():
                            ot_a = teacher(xa)
                            s_t = compute_tsm(ot_a["z"])
                            t_d = ot_a["density"]
                        s_s = compute_tsm(os_a["emb"].transpose(1, 2))
                        tsm_sq = (s_s - s_t).pow(2)
                        if regime == "Unweighted_KD":
                            l_rel = tsm_sq.mean()
                        else:
                            td = t_d.clamp(min=0.0)
                            w = torch.sqrt(td.unsqueeze(2) * td.unsqueeze(1) + 1e-8) + 0.05
                            w = w / w.mean(dim=(1, 2), keepdim=True).clamp(min=1e-6)
                            l_rel = (w * tsm_sq).mean()
                        loss = loss + 0.5 * l_rel + 0.5 * F.mse_loss(os_a["density"], t_d)
                scaler.scale(loss).backward()
                torch.nn.utils.clip_grad_norm_(student.parameters(), 1.5)
                scaler.step(opt)
                scaler.update()
            sched.step()
            if ep % 5 == 0 or ep == epochs:
                _, vp, vg = eval_densities_fullvideo(student, rep_va, device, 256)
                vm = compute_mae_obo(vp, vg)
                sc = vm["MAE"] - 0.15 * vm["OBO"]
                if sc < best_score:
                    best_score = sc
                    best_state = {k: v.cpu().clone() for k, v in student.state_dict().items()}
        student.load_state_dict(best_state)
        torch.save({"model": best_state, "regime": regime, "seed": seed}, ckpt_path)

    # Export to FP32 ONNX + REAL Static QDQ-INT8 (EXACT same 32-clip calibration as Table 2!)
    student_cpu = student.cpu().eval()
    fp_p = os.path.join(out_dir, "onnx", f"{regime}_s{seed}_fp32.onnx")
    q8_p = os.path.join(out_dir, "onnx", f"{regime}_s{seed}_qdq_int8.onnx")
    torch.onnx.export(
        DensityOnly(student_cpu).eval(),
        torch.from_numpy(rep_calib[0]),
        fp_p,
        input_names=["skeleton"],
        output_names=["density"],
        opset_version=14,
        do_constant_folding=True,
    )
    quantize_static(
        fp_p,
        q8_p,
        SimpleCalibReader("skeleton", rep_calib),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
    )
    rep = eval_ort_pair(fp_p, q8_p, rep_te)
    print(
        f"[REAL ORT QDQ | {regime:20s} | s={seed}] FP32 {rep['FP32_MAE']:.4f}/{rep['FP32_OBO']:.4f} -> "
        f"QDQ-INT8 {rep['INT8_MAE']:.4f}/{rep['INT8_OBO']:.4f} | E_N={rep['E_N_cont']:.4f} (Bias={rep['Signed_Bias']:+.4f})",
        flush=True,
    )
    return rep


def run_calib_sensitivity(rep_tr, rep_te, ucf_tr, ucf_va, out_dir):
    print("\n=== 3-DISJOINT-CALIBRATION-SET SENSITIVITY (REAL ORT QDQ-INT8) ===", flush=True)
    res = {"RepCount": {}, "UCFRep": {}}
    os.makedirs(os.path.join(out_dir, "calib_onnx"), exist_ok=True)
    for dname, tr_s, te_s, fp_tr, fp_cv in [
        ("RepCount", rep_tr, rep_te, "deploy/onnx_codex/Rep_STFD_Loop_fp32.onnx", "deploy/onnx_codex/Rep_EdgeFitCountNet_v2_fp32.onnx"),
        ("UCFRep", ucf_tr, ucf_va, "deploy/onnx_codex/UCF_STFD_Loop_L4_fp32.onnx", "deploy/onnx_codex/UCF_EdgeFitCountNet_v2_fp32.onnx"),
    ]:
        for idx, start in enumerate([0, 32, 64]):
            c_arr = make_calib(tr_s, start, 32)
            q_tr = os.path.join(out_dir, "calib_onnx", f"{dname}_tr_s{idx}.onnx")
            q_cv = os.path.join(out_dir, "calib_onnx", f"{dname}_cv_s{idx}.onnx")
            quantize_static(fp_tr, q_tr, SimpleCalibReader("skeleton", c_arr), quant_format=QuantFormat.QDQ, activation_type=QuantType.QInt8, weight_type=QuantType.QInt8, per_channel=True)
            quantize_static(fp_cv, q_cv, SimpleCalibReader("skeleton", c_arr), quant_format=QuantFormat.QDQ, activation_type=QuantType.QInt8, weight_type=QuantType.QInt8, per_channel=True)
            mt = eval_ort_pair(fp_tr, q_tr, te_s)
            mc = eval_ort_pair(fp_cv, q_cv, te_s)
            ratio = round(mt["E_N_cont"] / max(mc["E_N_cont"], 1e-6), 2)
            res[dname][f"set_{idx}"] = {
                "calib_range": f"{start}..{start+31}",
                "STFD_Loop_MAE": mt["INT8_MAE"],
                "STFD_Loop_OBO": mt["INT8_OBO"],
                "STFD_Loop_E_N": mt["E_N_cont"],
                "ConvV2_MAE": mc["INT8_MAE"],
                "ConvV2_OBO": mc["INT8_OBO"],
                "ConvV2_E_N": mc["E_N_cont"],
                "drift_ratio": ratio,
            }
            print(f"  [{dname:8s} | set_{idx} ({start:02d}..{start+31:02d})] Loop E_N={mt['E_N_cont']:.3f} (OBO={mt['INT8_OBO']:.4f}) vs ConvV2 E_N={mc['E_N_cont']:.3f} (OBO={mc['INT8_OBO']:.4f}) | {ratio}x", flush=True)
    return res


def agg(runs):
    keys = ["FP32_MAE", "FP32_OBO", "INT8_MAE", "INT8_OBO", "E_R", "E_N_cont", "E_N_round", "Signed_Bias"]
    return {
        k: {
            "mean": round(float(np.mean([r[k] for r in runs])), 4),
            "std_ddof0": round(float(np.std([r[k] for r in runs], ddof=0)), 4),
            "std_ddof1": round(float(np.std([r[k] for r in runs], ddof=1)), 4),
        }
        for k in keys
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--regimes", nargs="+", default=["Direct", "Unweighted_KD", "Weighted_Periodic_KD"])
    parser.add_argument("--run-calib", action="store_true")
    parser.add_argument("--out-json", type=str, default="experiments/optionA_real_ort/summary.json")
    args = parser.parse_args()

    out_dir = os.path.dirname(args.out_json)
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    rep_tr = load_csv_samples("data/skeletons/train.csv", "data/skeletons/train", "repcount")
    rep_va = load_csv_samples("data/skeletons/valid.csv", "data/skeletons/valid", "repcount")
    rep_te = load_csv_samples("data/skeletons/test.csv", "data/skeletons/test", "repcount")
    rep_calib = make_calib(rep_tr, 0, 32)

    teacher = STFDCountNet(
        in_channels=7, num_joints=17, seq_len=256, dim=128, num_heads=8,
        num_temp_layers=3, mode="loop", use_spatial=True, use_motion=True,
    ).to(device)
    teacher.load_state_dict(torch.load("experiments/sweep_pams_0.15/best.pt", map_location="cpu", weights_only=False)["model"], strict=False)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False

    seeds = [42, 102, 202]
    out = {"seeds": seeds, "per_run": {}, "summary": {}}
    for reg in args.regimes:
        runs = [train_and_ort_eval(reg, s, teacher, rep_tr, rep_va, rep_te, rep_calib, device, out_dir, epochs=45) for s in seeds]
        out["per_run"][reg] = runs
        out["summary"][reg] = agg(runs)

    if args.run_calib:
        ucf_tr = load_csv_samples("data/ucfrep/skeletons/train.csv", "data/ucfrep/skeletons/train", "ucfrep")
        ucf_va = load_csv_samples("data/ucfrep/skeletons/val.csv", "data/ucfrep/skeletons/val", "ucfrep")
        out["calibration_sensitivity"] = run_calib_sensitivity(rep_tr, rep_te, ucf_tr, ucf_va, out_dir)

    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("\n=== OPTION A PART COMPLETE ===", json.dumps(out["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
