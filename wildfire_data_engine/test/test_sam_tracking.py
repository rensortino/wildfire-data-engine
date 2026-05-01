#!/usr/bin/env python3
"""
Test SAM3 tracking capabilities on the validation dataset.
For each sequence, uses the first frame's bounding box as grounding
and tracks the object in subsequent frames.

Uses the native sam3 tracker (Sam3TrackerPredictor) so that both the
original HuggingFace weights and a fine-tuned .pt checkpoint can be
evaluated under the same tracking pipeline.
"""

import argparse
import os
import shutil
import sys
import tempfile

import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm

# Ensure native sam3 package is importable
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_sam3_root = os.path.join(PROJECT_ROOT, "sam3")
if _sam3_root not in sys.path:
    sys.path.insert(0, _sam3_root)

from sam3.model_builder import build_tracker, download_ckpt_from_hf  # noqa: E402


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------

def xywh_norm_to_xyxy_norm(bbox_xywh: np.ndarray) -> np.ndarray:
    """Convert normalised [cx, cy, w, h] to normalised [x1, y1, x2, y2]."""
    cx, cy, w, h = bbox_xywh
    return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])


def xywh_norm_to_xyxy_px(bbox_xywh: np.ndarray, img_w: int, img_h: int) -> np.ndarray:
    """Convert normalised [cx, cy, w, h] to pixel [x1, y1, x2, y2]."""
    cx, cy, w, h = bbox_xywh
    return np.array([
        (cx - w / 2) * img_w,
        (cy - h / 2) * img_h,
        (cx + w / 2) * img_w,
        (cy + h / 2) * img_h,
    ])


def calculate_iou(bbox1: np.ndarray, bbox2: np.ndarray) -> float:
    """IoU between two [x1, y1, x2, y2] boxes."""
    x1 = max(bbox1[0], bbox2[0])
    y1 = max(bbox1[1], bbox2[1])
    x2 = min(bbox1[2], bbox2[2])
    y2 = min(bbox1[3], bbox2[3])
    if x2 <= x1 or y2 <= y1:
        return 0.0
    inter = (x2 - x1) * (y2 - y1)
    a1 = (bbox1[2] - bbox1[0]) * (bbox1[3] - bbox1[1])
    a2 = (bbox2[2] - bbox2[0]) * (bbox2[3] - bbox2[1])
    return float(inter / (a1 + a2 - inter)) if (a1 + a2 - inter) > 0 else 0.0


def mask_to_bbox(mask: torch.Tensor) -> np.ndarray:
    """Convert a binary mask [H, W] to [x1, y1, x2, y2] or empty array."""
    if mask.ndim > 2:
        mask = mask.squeeze()
    coords = torch.nonzero(mask > 0, as_tuple=True)
    if len(coords[0]) == 0:
        return np.array([])
    y_min, y_max = coords[0].min().item(), coords[0].max().item()
    x_min, x_max = coords[1].min().item(), coords[1].max().item()
    return np.array([x_min, y_min, x_max, y_max], dtype=np.float32)


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_tracker(checkpoint: str | None, device: str):
    """
    Build a Sam3TrackerPredictor *with* its own vision backbone and load
    the base HuggingFace weights.  Optionally overlay fine-tuned weights.
    """
    print("Building native Sam3TrackerPredictor (with backbone)…")
    tracker = build_tracker(
        apply_temporal_disambiguation=True,
        with_backbone=True,
    )

    # --- load base weights from facebook/sam3 HF checkpoint -----------------
    base_ckpt_path = download_ckpt_from_hf()
    base_sd = torch.load(base_ckpt_path, map_location="cpu", weights_only=True)
    if "model" in base_sd and isinstance(base_sd["model"], dict):
        base_sd = base_sd["model"]

    mapped: dict[str, torch.Tensor] = {}
    for k, v in base_sd.items():
        if k.startswith("tracker."):
            mapped[k[len("tracker."):]] = v
        elif k.startswith("detector.backbone.vision_backbone."):
            mapped[k.replace(
                "detector.backbone.vision_backbone.",
                "backbone.vision_backbone.",
            )] = v
    missing, unexpected = tracker.load_state_dict(mapped, strict=False)
    loaded = len(mapped) - len(unexpected)
    print(f"  Base weights: {loaded} loaded, {len(missing)} missing, {len(unexpected)} unexpected")

    # --- optionally overlay fine-tuned weights ------------------------------
    if checkpoint:
        print(f"  Loading fine-tuned weights from: {checkpoint}")
        ft_sd = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if "model" in ft_sd and isinstance(ft_sd["model"], dict):
            ft_sd = ft_sd["model"]
        m2, u2 = tracker.load_state_dict(ft_sd, strict=False)
        n_loaded = len(ft_sd) - len(u2)
        print(f"  Fine-tuned: {n_loaded} keys overwritten, "
              f"{len(u2)} ignored (incompatible)")

    tracker = tracker.to(device)
    tracker.eval()
    return tracker


# ---------------------------------------------------------------------------
# Sequence tracking
# ---------------------------------------------------------------------------

def _prepare_temp_video_dir(image_paths: list[str], root_dir: str) -> str:
    """Create a temp dir of numbered JPEG symlinks for the native tracker."""
    tmp = tempfile.mkdtemp(prefix="sam3_seq_")
    for idx, rel_path in enumerate(image_paths):
        src = os.path.join(root_dir, rel_path)
        dst = os.path.join(tmp, f"{idx}.jpg")
        os.symlink(os.path.abspath(src), dst)
    return tmp


def track_sequence(tracker, image_paths: list[str], first_bbox_norm: np.ndarray,
                   root_dir: str) -> list[np.ndarray]:
    """
    Track an object through a sequence using the native Sam3TrackerPredictor.

    Args:
        tracker:  loaded Sam3TrackerPredictor
        image_paths:  ordered list of relative image paths
        first_bbox_norm:  normalised [cx, cy, w, h] bbox on the first frame
        root_dir:  prefix for image_paths

    Returns:
        list of per-frame bboxes in pixel [x1, y1, x2, y2] (or empty array)
    """
    tmp_dir = _prepare_temp_video_dir(image_paths, root_dir)
    try:
        inference_state = tracker.init_state(video_path=tmp_dir)

        # Convert normalised xywh → normalised xyxy for the box prompt
        box_xyxy_norm = xywh_norm_to_xyxy_norm(first_bbox_norm)

        # Add box on the first frame (rel_coordinates=True → values in [0, 1])
        tracker.add_new_points_or_box(
            inference_state,
            frame_idx=0,
            obj_id=1,
            box=torch.tensor(box_xyxy_norm, dtype=torch.float32),
            rel_coordinates=True,
        )

        predicted_bboxes: list[np.ndarray] = [np.array([])] * len(image_paths)

        # First frame: use the GT bbox itself (it's the conditioning input)
        first_img = Image.open(os.path.join(root_dir, image_paths[0]))
        w0, h0 = first_img.size
        predicted_bboxes[0] = xywh_norm_to_xyxy_px(first_bbox_norm, w0, h0)

        # Propagate through remaining frames
        for frame_idx, obj_ids, _low_masks, video_masks, _scores in tracker.propagate_in_video(
            inference_state,
            start_frame_idx=0,
            max_frame_num_to_track=len(image_paths),
            reverse=False,
            propagate_preflight=True,
        ):
            if frame_idx == 0:
                continue
            # video_masks: [num_obj, 1, H_orig, W_orig]
            mask = (video_masks[0, 0] > 0.0).cpu()
            bbox = mask_to_bbox(mask)
            if frame_idx < len(predicted_bboxes):
                predicted_bboxes[frame_idx] = bbox
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    return predicted_bboxes


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description="Evaluate SAM3 tracking on validation video sequences.",
    )
    p.add_argument(
        "--checkpoint", type=str, default=None,
        help="Fine-tuned .pt checkpoint to overlay on base HF weights.",
    )
    p.add_argument(
        "--output", type=str, required=True,
        help="Output CSV path (per-frame results).",
    )
    p.add_argument(
        "--iou-threshold", type=float, default=0.1,
        help="IoU threshold for a positive detection.",
    )
    return p.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    tracker = load_tracker(args.checkpoint, device)

    csv_path = os.path.join(PROJECT_ROOT, "data", "val", "dataset.csv")
    root_dir = os.path.join(PROJECT_ROOT, "data", "val")
    print(f"Loading dataset from: {csv_path}")
    df = pd.read_csv(csv_path)

    # Parse bbox strings
    def _parse_bbox(s):
        if pd.isna(s) or s == "":
            return np.array([])
        return np.array(s.split(), dtype=np.float32)

    df["bbox_arr"] = df["bbox"].apply(_parse_bbox)

    grouped = df.groupby("sequence", sort=False)
    print(f"  {len(df)} frames across {len(grouped)} sequences\n")

    frame_results: list[dict] = []

    for seq_name, grp in tqdm(grouped, desc="Tracking"):
        seq_df = grp.sort_values("image_path").reset_index(drop=True)
        if len(seq_df) < 2:
            continue

        first_bbox = seq_df.iloc[0]["bbox_arr"]
        if first_bbox.size == 0:
            continue

        image_paths = seq_df["image_path"].tolist()

        try:
            preds = track_sequence(tracker, image_paths, first_bbox, root_dir)
        except Exception as e:
            print(f"\n  Error on {seq_name}: {e}")
            continue

        # Compare with GT for each frame
        for i, row in seq_df.iterrows():
            gt_norm = row["bbox_arr"]
            pred = preds[row.name if isinstance(row.name, int) else seq_df.index.get_loc(i)]

            img_path = os.path.join(root_dir, row["image_path"])
            img = Image.open(img_path)
            w, h = img.size

            if gt_norm.size > 0:
                gt_px = xywh_norm_to_xyxy_px(gt_norm, w, h)
            else:
                gt_px = np.array([])

            if pred.size > 0 and gt_px.size > 0:
                iou = calculate_iou(pred, gt_px)
            else:
                iou = 0.0

            frame_results.append({
                "image_path": row["image_path"],
                "sequence": seq_name,
                "iou": round(iou, 4),
                "detected": iou >= args.iou_threshold,
                "gt_bbox": gt_px.tolist() if gt_px.size > 0 else [],
                "pred_bbox": pred.tolist() if pred.size > 0 else [],
            })

    # ------------------------------------------------------------------
    # Aggregate & save
    # ------------------------------------------------------------------
    results_df = pd.DataFrame(frame_results)

    total = len(results_df)
    detected = int(results_df["detected"].sum())
    iou_vals = results_df["iou"].values
    ap_thresholds = np.arange(0.5, 1.0, 0.05)

    overall = {
        "total_frames": total,
        "total_sequences": int(results_df["sequence"].nunique()),
        "detected_frames": detected,
        "detection_rate": detected / total if total else 0,
        "mean_iou": float(iou_vals.mean()),
        "mAP_50_95": float(np.mean([(iou_vals >= t).mean() for t in ap_thresholds])),
        "AP_50": float((iou_vals >= 0.5).mean()),
        "AP_75": float((iou_vals >= 0.75).mean()),
    }

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    results_df.to_csv(args.output, index=False)

    seq_output = os.path.splitext(args.output)[0] + "_per_sequence.csv"
    (
        results_df.groupby("sequence")
        .agg(mean_iou=("iou", "mean"),
             detection_rate=("detected", "mean"),
             num_frames=("image_path", "count"))
        .reset_index()
        .to_csv(seq_output, index=False)
    )

    tag = f"fine-tuned ({args.checkpoint})" if args.checkpoint else "base HuggingFace"
    print("\n" + "=" * 60)
    print("SAM3 TRACKING RESULTS")
    print("=" * 60)
    print(f"Model:            {tag}")
    print(f"IoU threshold:    {args.iou_threshold}")
    for k, v in overall.items():
        print(f"{k:20s}: {v:.4f}" if isinstance(v, float) else f"{k:20s}: {v}")
    print(f"\nPer-frame CSV:    {args.output}")
    print(f"Per-sequence CSV: {seq_output}")


if __name__ == "__main__":
    main()
