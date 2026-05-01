#!/usr/bin/env python3
"""
Generate smoke-segmentation masks for every annotated frame using the
fine-tuned SAM3 detector, prompted with:

  1. The text query  ``"smoke"``
  2. The frame's ground-truth bounding box (as a geometric positive prompt)

The mask whose derived bounding box has the highest IoU with the GT bbox is
selected. Masks are saved as 1-bit PNGs parallel to ``images/`` and the
``dataset.csv`` files are updated with a ``mask_path`` column so downstream
trainers (e.g. the tracker) can use real smoke masks instead of rectangular
bbox proxies.

Usage:
    python generate_smoke_masks.py                        # both splits, default fine-tuned ckpt
    python generate_smoke_masks.py --splits val           # just validation
    python generate_smoke_masks.py --checkpoint path.pt   # custom detector ckpt
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "sam3"))

from sam3.model_builder import build_sam3_image_model  # noqa: E402
from sam3.model.sam3_image_processor import Sam3Processor  # noqa: E402


DEFAULT_CHECKPOINT = os.path.join(
    PROJECT_ROOT,
    "sam3_wildfire_outputs_frozen",
    "checkpoints",
    "checkpoint.pt",
)


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------

def xywh_norm_to_xyxy_px(bbox, w, h):
    cx, cy, bw, bh = bbox
    return (
        (cx - bw / 2) * w,
        (cy - bh / 2) * h,
        (cx + bw / 2) * w,
        (cy + bh / 2) * h,
    )


def iou_xyxy(a, b):
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
    x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    if x2 <= x1 or y2 <= y1:
        return 0.0
    inter = (x2 - x1) * (y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def mask_to_bbox(mask_np):
    ys, xs = np.where(mask_np > 0)
    if len(xs) == 0:
        return None
    return (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)


def bbox_to_mask(bbox_xyxy, h, w):
    x1, y1, x2, y2 = [int(round(v)) for v in bbox_xyxy]
    x1 = max(0, min(x1, w)); x2 = max(0, min(x2, w))
    y1 = max(0, min(y1, h)); y2 = max(0, min(y2, h))
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[y1:y2, x1:x2] = 255
    return mask


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_detector(checkpoint_path, device):
    print("Building Sam3Image detector (base HuggingFace weights)…")
    model = build_sam3_image_model(
        load_from_HF=True,
        device=device,
        eval_mode=True,
        enable_segmentation=True,
    )
    if checkpoint_path:
        print(f"Loading fine-tuned checkpoint: {checkpoint_path}")
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        ft_sd = ckpt["model"] if "model" in ckpt else ckpt
        missing, unexpected = model.load_state_dict(ft_sd, strict=False)
        print(f"  Fine-tuned params loaded: {len(ft_sd)}  "
              f"(kept from base: {len(missing)}, ignored: {len(unexpected)})")
    return model


# ---------------------------------------------------------------------------
# Per-frame mask extraction
# ---------------------------------------------------------------------------

def pick_best_mask(state, gt_bbox_xyxy):
    """
    Pick the predicted mask whose bbox has the highest IoU with the GT.
    Returns (mask_uint8, bbox_xyxy, iou) or (None, None, 0.0) if no masks.
    """
    masks = state.get("masks")
    if masks is None or len(masks) == 0:
        return None, None, 0.0

    masks_np = masks.detach().cpu().numpy()
    if masks_np.ndim == 4:        # [N, 1, H, W]  → [N, H, W]
        masks_np = masks_np.squeeze(1)
    masks_np = masks_np.astype(np.uint8)
    best_iou = -1.0
    best_idx = -1
    best_bbox = None
    for i in range(masks_np.shape[0]):
        bbox = mask_to_bbox(masks_np[i])
        if bbox is None:
            continue
        iou = iou_xyxy(bbox, gt_bbox_xyxy)
        if iou > best_iou:
            best_iou = iou
            best_idx = i
            best_bbox = bbox

    if best_idx < 0:
        return None, None, 0.0

    return masks_np[best_idx] * 255, best_bbox, best_iou


# ---------------------------------------------------------------------------
# Per-split processing
# ---------------------------------------------------------------------------

def process_split(processor, split_dir, text_query, confidence_threshold,
                  iou_fallback_threshold, overwrite):
    csv_path = os.path.join(split_dir, "dataset.csv")
    if not os.path.exists(csv_path):
        print(f"  Skipping: no dataset.csv at {csv_path}")
        return

    df = pd.read_csv(csv_path)
    masks_root = os.path.join(split_dir, "masks")
    os.makedirs(masks_root, exist_ok=True)

    processor.confidence_threshold = confidence_threshold

    mask_paths = []
    stats = {"total": 0, "generated": 0, "fallback_bbox": 0, "no_bbox": 0, "mean_iou": []}

    for _, row in tqdm(df.iterrows(), total=len(df), desc=os.path.basename(split_dir)):
        stats["total"] += 1
        img_rel = row["image_path"]
        bbox_str = row["bbox"]

        mask_rel = os.path.join("masks", os.path.splitext(os.path.basename(img_rel))[0] + ".png")
        mask_abs = os.path.join(split_dir, mask_rel)

        if pd.isna(bbox_str) or bbox_str == "":
            mask_paths.append("")
            stats["no_bbox"] += 1
            continue

        if os.path.exists(mask_abs) and not overwrite:
            mask_paths.append(mask_rel)
            stats["generated"] += 1
            continue

        bbox_xywh = np.array(bbox_str.split(), dtype=np.float32)
        img_abs = os.path.join(split_dir, img_rel)
        image = Image.open(img_abs).convert("RGB")
        w, h = image.size

        gt_xyxy = xywh_norm_to_xyxy_px(bbox_xywh, w, h)

        # Text + geometric (box) prompt
        state = processor.set_image(image)
        state = processor.set_text_prompt(state=state, prompt=text_query)
        state = processor.add_geometric_prompt(
            box=bbox_xywh.tolist(), label=True, state=state,
        )

        mask_u8, _pred_bbox, iou = pick_best_mask(state, gt_xyxy)

        if mask_u8 is None or iou < iou_fallback_threshold:
            # Fall back to the rectangular bbox mask so training has a target.
            mask_u8 = bbox_to_mask(gt_xyxy, h, w)
            stats["fallback_bbox"] += 1
        else:
            stats["mean_iou"].append(iou)

        stats["generated"] += 1

        # Save as PNG mode "L" (grayscale, values 0/255). Keeps filesize small.
        Image.fromarray(mask_u8, mode="L").save(mask_abs, optimize=True)
        mask_paths.append(mask_rel)

    df["mask_path"] = mask_paths
    df.to_csv(csv_path, index=False)

    mean_iou = np.mean(stats["mean_iou"]) if stats["mean_iou"] else 0.0
    print(f"  {os.path.basename(split_dir)} done:")
    print(f"    total frames         : {stats['total']}")
    print(f"    masks generated      : {stats['generated']}")
    print(f"    missing bbox (skipped): {stats['no_bbox']}")
    print(f"    fell back to bbox-mask: {stats['fallback_bbox']}")
    print(f"    mean IoU (kept masks) : {mean_iou:.4f}")
    print(f"  Updated CSV: {csv_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=str, default=DEFAULT_CHECKPOINT,
                   help="Fine-tuned detector checkpoint (.pt). Use '' for base model.")
    p.add_argument("--data-root", type=str, default=os.path.join(PROJECT_ROOT, "data"))
    p.add_argument("--splits", nargs="+", default=["train", "val"],
                   choices=["train", "val"])
    p.add_argument("--text-query", type=str, default="smoke")
    p.add_argument("--confidence-threshold", type=float, default=0.1,
                   help="Detector confidence threshold (low → keep more candidates).")
    p.add_argument("--iou-fallback-threshold", type=float, default=0.1,
                   help="If the best predicted mask's IoU with the GT bbox is below this, "
                        "write a rectangular bbox mask instead.")
    p.add_argument("--overwrite", action="store_true",
                   help="Re-generate existing mask files.")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    ckpt_path = args.checkpoint if args.checkpoint else None
    model = load_detector(ckpt_path, device)
    processor = Sam3Processor(model, confidence_threshold=args.confidence_threshold,
                              device=device)

    for split in args.splits:
        split_dir = os.path.join(args.data_root, split)
        print(f"\n── {split} ──")
        process_split(
            processor,
            split_dir,
            text_query=args.text_query,
            confidence_threshold=args.confidence_threshold,
            iou_fallback_threshold=args.iou_fallback_threshold,
            overwrite=args.overwrite,
        )

    print("\nDone.")


if __name__ == "__main__":
    main()
