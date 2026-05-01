#!/usr/bin/env python3
"""
Data engine: annotate a video sequence from clicks on the first frame.

Pipeline:
  1. User provides one or more points on frame 0 (positive points mark
     smoke, negative points mark background).
  2. SAM3 tracker is seeded with those points and propagates the mask
     across the whole sequence — no bbox constraint.
  3. The tracker's native-resolution mask is the annotation for every
     frame.

Outputs per frame:
  - {out_dir}/masks/{NNNNN}.png        binary mask (full resolution)
  - {out_dir}/annotations.csv          bbox, tracker score, review flag

Usage:
    python data_engine.py \\
        --sequence-dir path/to/frames \\
        --first-points "x1,y1,1 x2,y2,1 x3,y3,0" \\
        --out-dir     path/to/labels
"""

import argparse
import os
import shutil
import sys
import tempfile
from dataclasses import dataclass, asdict
from typing import Optional

import numpy as np
import pandas as pd
import torch
from PIL import Image

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "sam3"))

from sam3.model_builder import (  # noqa: E402
    build_tracker,
    download_ckpt_from_hf,
)


IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp")


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------

def mask_to_bbox_xyxy(mask_np: np.ndarray) -> Optional[tuple[int, int, int, int]]:
    ys, xs = np.where(mask_np > 0)
    if xs.size == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


# ---------------------------------------------------------------------------
# Per-frame result
# ---------------------------------------------------------------------------

@dataclass
class FrameResult:
    frame_idx: int
    image_path: str
    mask_path: str
    bbox_xyxy: Optional[list[int]]
    tracker_score: float
    mask_area: int
    area_ratio: float     # area / prev-frame area (1.0 on frame 0)
    needs_review: bool


# ---------------------------------------------------------------------------
# Data engine
# ---------------------------------------------------------------------------

class DataEngine:
    def __init__(
        self,
        tracker_ckpt: Optional[str] = None,
        device: Optional[str] = None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._build_tracker(tracker_ckpt)

    # -------------------- model loading --------------------

    def _build_tracker(self, ft_ckpt: Optional[str]):
        print("Loading SAM3 tracker (base HF weights)…")
        tracker = build_tracker(apply_temporal_disambiguation=True, with_backbone=True)
        base_sd = torch.load(download_ckpt_from_hf(), map_location="cpu", weights_only=True)
        if "model" in base_sd and isinstance(base_sd["model"], dict):
            base_sd = base_sd["model"]
        mapped = {}
        for k, v in base_sd.items():
            if k.startswith("tracker."):
                mapped[k[len("tracker."):]] = v
            elif k.startswith("detector.backbone.vision_backbone."):
                mapped[k.replace("detector.backbone.vision_backbone.",
                                 "backbone.vision_backbone.")] = v
        tracker.load_state_dict(mapped, strict=False)

        if ft_ckpt:
            print(f"  Overlaying tracker fine-tune: {ft_ckpt}")
            ft = torch.load(ft_ckpt, map_location="cpu", weights_only=False)
            ft_sd = ft["model"] if "model" in ft else ft
            tracker.load_state_dict(ft_sd, strict=False)

        self.tracker = tracker.to(self.device).eval()

    # -------------------- sequence annotation --------------------

    def annotate_sequence(
        self,
        frame_paths: list[str],
        first_points: list[tuple[float, float, int]],
        out_dir: str,
        tracker_score_min: float = 0.0,
        area_ratio_min: float = 0.2,
        area_ratio_max: float = 5.0,
        progress_cb=None,
    ) -> list[FrameResult]:
        """
        first_points: list of (x_pixel, y_pixel, label) with label=1 positive, 0 negative.
                      Coordinates are in pixels on the native frame-0 image.
        """
        assert len(frame_paths) >= 1
        if not first_points:
            raise ValueError("At least one positive point is required on frame 0.")
        if not any(p[2] == 1 for p in first_points):
            raise ValueError("At least one positive point (label=1) is required.")

        os.makedirs(out_dir, exist_ok=True)
        os.makedirs(os.path.join(out_dir, "masks"), exist_ok=True)

        # Normalise pixel clicks to [0, 1] using frame-0 size.
        first_img = Image.open(frame_paths[0])
        W0, H0 = first_img.size
        points_norm = np.array(
            [(p[0] / W0, p[1] / H0) for p in first_points], dtype=np.float32,
        )
        labels_np = np.array([int(p[2]) for p in first_points], dtype=np.int32)

        tmp_dir = tempfile.mkdtemp(prefix="data_engine_")
        try:
            for i, p in enumerate(frame_paths):
                os.symlink(os.path.abspath(p), os.path.join(tmp_dir, f"{i:05d}.jpg"))

            state = self.tracker.init_state(video_path=tmp_dir)
            self.tracker.add_new_points_or_box(
                inference_state=state,
                frame_idx=0, obj_id=1,
                points=torch.from_numpy(points_norm),
                labels=torch.from_numpy(labels_np),
                rel_coordinates=True,
            )

            results: list[FrameResult] = []
            total = len(frame_paths)
            prev_area: Optional[int] = None

            for (frame_idx, _obj_ids, _low_masks, video_masks, _scores
                 ) in self.tracker.propagate_in_video(
                state, start_frame_idx=0, max_frame_num_to_track=total - 1,
                reverse=False, propagate_preflight=True,
            ):
                mask_np = (video_masks[0, 0] > 0).detach().cpu().numpy().astype(np.uint8)
                bbox = mask_to_bbox_xyxy(mask_np)
                area = int(mask_np.sum())

                # Tracker object score (from the tracker's internal output dict).
                out_dict = state.get("output_dict", {})
                frame_out = (out_dict.get("cond_frame_outputs", {}).get(frame_idx)
                             or out_dict.get("non_cond_frame_outputs", {}).get(frame_idx))
                tracker_score = 0.0
                if frame_out is not None and "object_score_logits" in frame_out:
                    tracker_score = float(frame_out["object_score_logits"].mean().item())

                # Area-ratio drift signal (how much mask grew/shrunk vs last frame).
                if prev_area is None or prev_area == 0:
                    area_ratio = 1.0
                else:
                    area_ratio = area / prev_area

                frame_path = frame_paths[frame_idx]
                mask_rel = os.path.join("masks", f"{frame_idx:05d}.png")
                mask_abs = os.path.join(out_dir, mask_rel)
                Image.fromarray(mask_np * 255).save(mask_abs, optimize=True)

                needs_review = (
                    area == 0
                    or tracker_score < tracker_score_min
                    or area_ratio < area_ratio_min
                    or area_ratio > area_ratio_max
                )

                res = FrameResult(
                    frame_idx=frame_idx,
                    image_path=os.path.abspath(frame_path),
                    mask_path=mask_rel,
                    bbox_xyxy=list(bbox) if bbox is not None else None,
                    tracker_score=tracker_score,
                    mask_area=area,
                    area_ratio=float(area_ratio),
                    needs_review=needs_review,
                )
                results.append(res)
                if area > 0:
                    prev_area = area

                if progress_cb is not None:
                    progress_cb(frame_idx, total, res)

            results.sort(key=lambda r: r.frame_idx)
            self._write_csv(results, os.path.join(out_dir, "annotations.csv"))
            return results
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    @staticmethod
    def _write_csv(results: list[FrameResult], csv_path: str):
        rows = []
        for r in results:
            row = asdict(r)
            if row["bbox_xyxy"] is not None:
                row["bbox_xyxy"] = " ".join(str(v) for v in row["bbox_xyxy"])
            rows.append(row)
        pd.DataFrame(rows).to_csv(csv_path, index=False)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _gather_frames(sequence_dir: str) -> list[str]:
    files = sorted(
        f for f in os.listdir(sequence_dir)
        if f.lower().endswith(IMAGE_EXTS)
    )
    return [os.path.join(sequence_dir, f) for f in files]


def _parse_points(s: str) -> list[tuple[float, float, int]]:
    """
    Parse '--first-points' string. Format: space-separated points, each
    'x,y' (positive) or 'x,y,label' (label = 1 positive, 0 negative).
    """
    out: list[tuple[float, float, int]] = []
    for tok in s.replace(";", " ").split():
        parts = [p for p in tok.split(",") if p]
        if len(parts) == 2:
            x, y = parts
            label = 1
        elif len(parts) == 3:
            x, y, lbl = parts
            label = int(lbl)
        else:
            raise argparse.ArgumentTypeError(
                f"Bad point '{tok}': expected 'x,y' or 'x,y,label'."
            )
        out.append((float(x), float(y), int(label)))
    if not out:
        raise argparse.ArgumentTypeError("No points parsed.")
    return out


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--sequence-dir", required=True,
                   help="Directory of ordered frames (jpg/png).")
    p.add_argument("--first-points", type=_parse_points, required=True,
                   help="Space-separated points on frame 0 in pixels: "
                        "'x,y' (positive) or 'x,y,label'.")
    p.add_argument("--out-dir", required=True,
                   help="Output directory for masks/ and annotations.csv.")
    p.add_argument("--tracker-score-min", type=float, default=0.0,
                   help="Frames with tracker object score below this are flagged.")
    p.add_argument("--area-ratio-min", type=float, default=0.2,
                   help="Flag frames where mask area shrinks by more than this factor.")
    p.add_argument("--area-ratio-max", type=float, default=5.0,
                   help="Flag frames where mask area grows by more than this factor.")
    p.add_argument("--tracker-ckpt", default=None,
                   help="Optional tracker fine-tune overlay (.pt).")
    return p.parse_args()


def main():
    args = parse_args()

    frames = _gather_frames(args.sequence_dir)
    if not frames:
        print(f"No images found in {args.sequence_dir}", file=sys.stderr)
        sys.exit(1)
    print(f"Found {len(frames)} frames in {args.sequence_dir}")

    engine = DataEngine(tracker_ckpt=args.tracker_ckpt)
    results = engine.annotate_sequence(
        frame_paths=frames,
        first_points=args.first_points,
        out_dir=args.out_dir,
        tracker_score_min=args.tracker_score_min,
        area_ratio_min=args.area_ratio_min,
        area_ratio_max=args.area_ratio_max,
    )

    n = len(results)
    n_review = sum(1 for r in results if r.needs_review)
    n_empty = sum(1 for r in results if r.mask_area == 0)
    mean_score = float(np.mean([r.tracker_score for r in results] or [0]))

    print("\n===== Data engine summary =====")
    print(f"  Frames processed : {n}")
    print(f"  empty masks      : {n_empty}")
    print(f"  needs_review     : {n_review}")
    print(f"  mean track score : {mean_score:+.3f}")
    print(f"  Wrote annotations: {os.path.join(args.out_dir, 'annotations.csv')}")


if __name__ == "__main__":
    main()
