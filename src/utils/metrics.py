"""Standard Repetitive Action Counting (RAC) & Compliance Evaluation Metrics."""

import numpy as np


def compute_mae_obo(pred_counts: np.ndarray, gt_counts: np.ndarray, eps: float = 1e-1) -> dict:
    """
    Standard RepCount / UCFRep metrics:
    - MAE: Mean Absolute Error normalized by ground-truth count
    - OBO: Off-By-One Accuracy (|round(pred) - gt| <= 1)
    """
    pred = np.asarray(pred_counts, dtype=np.float64)
    gt = np.asarray(gt_counts, dtype=np.float64)
    mae = np.mean(np.abs(pred - gt) / (gt + eps))
    obo = np.mean((np.abs(np.round(pred) - gt) <= 1.0).astype(np.float64))
    return {"MAE": float(mae), "OBO": float(obo)}


def compute_compliance_metrics(pred_valid: np.ndarray, gt_valid: np.ndarray) -> dict:
    """Binary compliance / invalid-rep interception metrics (Ch4)."""
    p = np.asarray(pred_valid, dtype=np.int32)
    g = np.asarray(gt_valid, dtype=np.int32)
    tp = np.sum((p == 1) & (g == 1))
    fp = np.sum((p == 1) & (g == 0))
    fn = np.sum((p == 0) & (g == 1))
    tn = np.sum((p == 0) & (g == 0))
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-8)
    fpr = fp / max(fp + tn, 1)  # Invalid rep miscounted rate (lower is better)
    return {
        "Precision": float(precision),
        "Recall": float(recall),
        "F1": float(f1),
        "Invalid_FPR": float(fpr),
    }
