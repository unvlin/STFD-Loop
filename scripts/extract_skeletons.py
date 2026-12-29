"""
Batch 2D Skeleton Extractor using YOLO11-Pose (COCO-17) on GPU.
Extracts primary-person (T, 17, 3) [x, y, conf] arrays from RepCount-A / UCFRep / custom videos.

Usage:
    python scripts/extract_skeletons.py --video-dir F:/RepCount/video/train --out-dir D:/EdgeFitCount/data/skeletons/train --model yolo11s-pose.pt
"""

import argparse
import glob
import os
import cv2
import numpy as np
from tqdm import tqdm
from ultralytics import YOLO


def select_primary_person(boxes_xyxy: np.ndarray, kpts_xyc: np.ndarray, img_w: int, img_h: int, prev_center=None):
    """Select the most central & largest person, with temporal continuity to suppress background bystanders."""
    n = len(boxes_xyxy)
    if n == 0:
        return None, prev_center
    if n == 1:
        x1, y1, x2, y2 = boxes_xyxy[0]
        return kpts_xyc[0], np.array([(x1 + x2) * 0.5, (y1 + y2) * 0.5], dtype=np.float32)

    img_center = np.array([img_w * 0.5, img_h * 0.5], dtype=np.float32)
    diag = np.hypot(img_w, img_h) + 1e-6

    best_idx = 0
    best_score = -1e9
    for i in range(n):
        x1, y1, x2, y2 = boxes_xyxy[i]
        area = max(0.0, (x2 - x1) * (y2 - y1)) / (img_w * img_h + 1e-6)
        center = np.array([(x1 + x2) * 0.5, (y1 + y2) * 0.5], dtype=np.float32)
        dist_center = np.linalg.norm(center - img_center) / diag
        score = 2.0 * area - 1.0 * dist_center
        if prev_center is not None:
            dist_prev = np.linalg.norm(center - prev_center) / diag
            score -= 1.5 * dist_prev
        if score > best_score:
            best_score = score
            best_idx = i

    x1, y1, x2, y2 = boxes_xyxy[best_idx]
    new_center = np.array([(x1 + x2) * 0.5, (y1 + y2) * 0.5], dtype=np.float32)
    return kpts_xyc[best_idx], new_center


def extract_video_skeleton(model: YOLO, video_path: str, device: str = "0", imgsz: int = 640) -> np.ndarray:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frames_kpts = []
    prev_center = None
    last_valid = np.zeros((17, 3), dtype=np.float32)

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        res = model.predict(frame, device=device, imgsz=imgsz, verbose=False)[0]
        if res.keypoints is not None and res.boxes is not None and len(res.boxes) > 0:
            boxes = res.boxes.xyxy.cpu().numpy()
            kpts = res.keypoints.data.cpu().numpy()  # (N, 17, 3) [x, y, conf]
            kpt, prev_center = select_primary_person(boxes, kpts, w, h, prev_center)
            if kpt is not None:
                # Normalize pixel x, y into [0, 1]
                kpt_norm = kpt.copy()
                kpt_norm[:, 0] /= max(w, 1)
                kpt_norm[:, 1] /= max(h, 1)
                last_valid = kpt_norm.astype(np.float32)
                frames_kpts.append(last_valid)
                continue
        # Fallback: carry previous pose with decayed confidence
        decayed = last_valid.copy()
        decayed[:, 2] *= 0.2
        frames_kpts.append(decayed)

    cap.release()
    if len(frames_kpts) == 0:
        return np.zeros((1, 17, 3), dtype=np.float32)
    return np.stack(frames_kpts, axis=0)  # (T, 17, 3)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video-dir", type=str, required=True)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--model", type=str, default="yolo11s-pose.pt")
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    model = YOLO(args.model)

    exts = ("*.mp4", "*.avi", "*.mov", "*.mkv")
    videos = []
    for ext in exts:
        videos.extend(glob.glob(os.path.join(args.video_dir, "**", ext), recursive=True))
    videos = sorted(videos)
    print(f"Found {len(videos)} videos in {args.video_dir}")

    for vp in tqdm(videos, desc="Extracting skeletons"):
        stem = os.path.splitext(os.path.basename(vp))[0]
        out_path = os.path.join(args.out_dir, f"{stem}.npy")
        if os.path.exists(out_path):
            continue
        try:
            kpts = extract_video_skeleton(model, vp, device=args.device, imgsz=args.imgsz)
            np.save(out_path, kpts)
        except Exception as e:
            print(f"[WARN] Failed on {vp}: {e}")


if __name__ == "__main__":
    main()
