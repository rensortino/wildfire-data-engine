#!/usr/bin/env python3
"""
Fine-tune the SAM3 *tracker* on the wildfire smoke detection dataset.

Freezes the vision backbone while training the memory-attention encoder,
SAM mask decoder, memory encoder, prompt encoder, and object pointer.

The dataset is organised as video sequences with per-frame bounding boxes.
On each training step a random sequence is sampled, the first frame's bbox
is given as the conditioning prompt, and the tracker propagates through the
remaining frames.  The loss is a combination of mask BCE + Dice computed
against bbox-derived ground-truth masks.

Usage:
    python train_sam3_tracker.py                       # defaults
    python train_sam3_tracker.py --epochs 30 --lr 5e-5
    python train_sam3_tracker.py --resume checkpoints/tracker_ep10.pt
"""

import argparse
import math
import os
import random
import sys
import time
import types
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "sam3"))

from sam3.model_builder import build_tracker, download_ckpt_from_hf  # noqa: E402
from sam3.model.sam3_tracker_base import NO_OBJ_SCORE  # noqa: E402
from sam3.model.memory import SimpleMaskEncoder  # noqa: E402


# ---------------------------------------------------------------------------
# Training patches: fix tracker fine-tuning by teacher-forcing obj presence
# ---------------------------------------------------------------------------
# The stock Sam3TrackerPredictor hard-zeros the predicted mask to NO_OBJ_SCORE
# when object_score_logits <= 0, and pollutes spatial memory with
# no_obj_embed_spatial in the same condition. Because our training data always
# has smoke present AND we never supervise object_score_logits, early iterations
# zero out the mask (no gradient to mask decoder) and corrupt memory — the
# tracker converges to "emit on frame 0, nothing afterwards". These patches
# teacher-force is_obj_appearing=True during training; inference is unchanged.

def _patched_forward_sam_heads(
    self,
    backbone_features,
    point_inputs=None,
    mask_inputs=None,
    high_res_features=None,
    multimask_output=False,
    gt_masks=None,
):
    B = backbone_features.size(0)
    device = backbone_features.device

    if point_inputs is not None:
        sam_point_coords = point_inputs["point_coords"]
        sam_point_labels = point_inputs["point_labels"]
    else:
        sam_point_coords = torch.zeros(B, 1, 2, device=device)
        sam_point_labels = -torch.ones(B, 1, dtype=torch.int32, device=device)

    if mask_inputs is not None:
        if mask_inputs.shape[-2:] != self.sam_prompt_encoder.mask_input_size:
            sam_mask_prompt = F.interpolate(
                mask_inputs.float(),
                size=self.sam_prompt_encoder.mask_input_size,
                align_corners=False, mode="bilinear", antialias=True,
            )
        else:
            sam_mask_prompt = mask_inputs
    else:
        sam_mask_prompt = None

    sparse_embeddings, dense_embeddings = self.sam_prompt_encoder(
        points=(sam_point_coords, sam_point_labels),
        boxes=None, masks=sam_mask_prompt,
    )
    sparse_embeddings = self._maybe_clone(sparse_embeddings)
    dense_embeddings = self._maybe_clone(dense_embeddings)
    image_pe = self._maybe_clone(self.sam_prompt_encoder.get_dense_pe())

    (low_res_multimasks, ious, sam_output_tokens,
     object_score_logits) = self.sam_mask_decoder(
        image_embeddings=backbone_features,
        image_pe=image_pe,
        sparse_prompt_embeddings=sparse_embeddings,
        dense_prompt_embeddings=dense_embeddings,
        multimask_output=multimask_output,
        repeat_image=False,
        high_res_features=high_res_features,
    )
    low_res_multimasks = self._maybe_clone(low_res_multimasks)
    ious = self._maybe_clone(ious)
    sam_output_tokens = self._maybe_clone(sam_output_tokens)
    object_score_logits = self._maybe_clone(object_score_logits)

    if self.training:
        # Our training data always has smoke present → teacher-force.
        is_obj_appearing = torch.ones(B, 1, dtype=torch.bool, device=device)
    else:
        is_obj_appearing = object_score_logits > 0

    low_res_multimasks = torch.where(
        is_obj_appearing[:, None, None],
        low_res_multimasks, NO_OBJ_SCORE,
    )
    low_res_multimasks = low_res_multimasks.float()
    high_res_multimasks = F.interpolate(
        low_res_multimasks, size=(self.image_size, self.image_size),
        mode="bilinear", align_corners=False,
    )

    sam_output_token = sam_output_tokens[:, 0]
    if multimask_output:
        best_iou_inds = torch.argmax(ious, dim=-1)
        batch_inds = torch.arange(B, device=device)
        low_res_masks = low_res_multimasks[batch_inds, best_iou_inds].unsqueeze(1)
        high_res_masks = high_res_multimasks[batch_inds, best_iou_inds].unsqueeze(1)
        if sam_output_tokens.size(1) > 1:
            sam_output_token = sam_output_tokens[batch_inds, best_iou_inds]
    else:
        low_res_masks, high_res_masks = low_res_multimasks, high_res_multimasks

    obj_ptr = self.obj_ptr_proj(sam_output_token)
    lambda_is_obj_appearing = is_obj_appearing.float()
    obj_ptr = lambda_is_obj_appearing * obj_ptr
    obj_ptr = obj_ptr + (1 - lambda_is_obj_appearing) * self.no_obj_ptr

    return (
        low_res_multimasks, high_res_multimasks, ious,
        low_res_masks, high_res_masks, obj_ptr, object_score_logits,
    )


def _patched_encode_new_memory(
    self, image, current_vision_feats, feat_sizes,
    pred_masks_high_res, object_score_logits,
    is_mask_from_pts, output_dict=None, is_init_cond_frame=False,
):
    B = current_vision_feats[-1].size(1)
    C = self.hidden_dim
    H, W = feat_sizes[-1]
    pix_feat = current_vision_feats[-1].permute(1, 2, 0).view(B, C, H, W)
    if self.non_overlap_masks_for_mem_enc and not self.training:
        pred_masks_high_res = self._apply_non_overlapping_constraints(pred_masks_high_res)
    if is_mask_from_pts and not self.training:
        mask_for_mem = (pred_masks_high_res > 0).float()
    else:
        mask_for_mem = torch.sigmoid(pred_masks_high_res)
    if self.sigmoid_scale_for_mem_enc != 1.0:
        mask_for_mem = mask_for_mem * self.sigmoid_scale_for_mem_enc
    if self.sigmoid_bias_for_mem_enc != 0.0:
        mask_for_mem = mask_for_mem + self.sigmoid_bias_for_mem_enc

    if isinstance(self.maskmem_backbone, SimpleMaskEncoder):
        pix_feat = pix_feat.view_as(pix_feat)
        maskmem_out = self.maskmem_backbone(pix_feat, mask_for_mem, skip_mask_sigmoid=True)
    else:
        maskmem_out = self.maskmem_backbone(image, pix_feat, mask_for_mem)
    maskmem_features = self._maybe_clone(maskmem_out["vision_features"])
    maskmem_pos_enc = [self._maybe_clone(m) for m in maskmem_out["vision_pos_enc"]]

    if not self.training:
        is_obj_appearing = (object_score_logits > 0).float()
        maskmem_features = maskmem_features + (
            1 - is_obj_appearing[..., None, None]
        ) * self.no_obj_embed_spatial[..., None, None].expand(*maskmem_features.shape)

    return maskmem_features, maskmem_pos_enc


def apply_training_patches(tracker: nn.Module):
    """Install teacher-force patches on a tracker instance."""
    tracker._forward_sam_heads = types.MethodType(_patched_forward_sam_heads, tracker)
    tracker._encode_new_memory = types.MethodType(_patched_encode_new_memory, tracker)
    print("Training patches applied: _forward_sam_heads, _encode_new_memory")


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class WildfireSequenceDataset(Dataset):
    """
    Yields variable-length video sequences of (frames, bboxes, masks).

    Masks are real smoke segmentations produced by ``generate_smoke_masks.py``
    (using the fine-tuned SAM3 detector prompted with text + GT bbox).
    Sequences without per-frame masks are dropped.
    """

    def __init__(self, csv_path: str, root_dir: str,
                 max_seq_len: int = 8, image_size: int = 1008,
                 require_masks: bool = True):
        df = pd.read_csv(csv_path)
        self.root_dir = root_dir
        self.image_size = image_size
        self.max_seq_len = max_seq_len
        self.require_masks = require_masks

        if require_masks and "mask_path" not in df.columns:
            raise RuntimeError(
                f"{csv_path} has no 'mask_path' column. "
                "Run generate_smoke_masks.py first.",
            )

        self.sequences: list[list[dict]] = []
        for _, grp in df.groupby("sequence", sort=False):
            rows = grp.sort_values("image_path").to_dict("records")
            valid = []
            for r in rows:
                if pd.isna(r["bbox"]) or r["bbox"] == "":
                    continue
                parts = r["bbox"].split()
                if len(parts) != 4:
                    continue
                if require_masks:
                    mp = r.get("mask_path", "")
                    if pd.isna(mp) or mp == "":
                        continue
                    if not os.path.exists(os.path.join(root_dir, mp)):
                        continue
                r["bbox_arr"] = np.array(parts, dtype=np.float32)
                valid.append(r)
            if len(valid) >= 2:
                self.sequences.append(valid)

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        seq = self.sequences[idx]
        if len(seq) > self.max_seq_len:
            rest = random.sample(seq[1:], self.max_seq_len - 1)
            rest.sort(key=lambda r: r["image_path"])
            seq = [seq[0]] + rest

        frames = []
        masks = []
        bboxes_norm = []
        img_mean = torch.tensor([0.5, 0.5, 0.5])[:, None, None]
        img_std = torch.tensor([0.5, 0.5, 0.5])[:, None, None]

        for r in seq:
            # Image
            img = Image.open(os.path.join(self.root_dir, r["image_path"])).convert("RGB")
            img = img.resize((self.image_size, self.image_size), Image.BILINEAR)
            t = torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255.0
            t = (t - img_mean) / img_std
            frames.append(t)

            # Mask (binary, resize with NEAREST to preserve hard edges)
            if self.require_masks:
                m = Image.open(os.path.join(self.root_dir, r["mask_path"])).convert("L")
                m = m.resize((self.image_size, self.image_size), Image.NEAREST)
                m_arr = (np.array(m) > 127).astype(np.float32)
                masks.append(torch.from_numpy(m_arr).unsqueeze(0))

            bboxes_norm.append(torch.from_numpy(r["bbox_arr"]))

        frames = torch.stack(frames)        # [T, 3, H, W]
        bboxes_norm = torch.stack(bboxes_norm)  # [T, 4]
        masks_tensor = (
            torch.stack(masks) if self.require_masks
            else torch.empty(frames.shape[0], 1, self.image_size, self.image_size)
        )                                    # [T, 1, H, W]
        return frames, bboxes_norm, masks_tensor


def collate_single(batch):
    """Collate for batch_size=1 (variable sequence lengths)."""
    return batch[0]


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------

def bbox_to_mask(bboxes_norm: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """Convert normalised [cx, cy, w, h] bboxes to binary masks [T, 1, H, W]."""
    T = bboxes_norm.shape[0]
    masks = torch.zeros(T, 1, h, w, device=bboxes_norm.device)
    for i in range(T):
        cx, cy, bw, bh = bboxes_norm[i]
        x1 = int(max((cx - bw / 2) * w, 0))
        y1 = int(max((cy - bh / 2) * h, 0))
        x2 = int(min((cx + bw / 2) * w, w))
        y2 = int(min((cy + bh / 2) * h, h))
        masks[i, 0, y1:y2, x1:x2] = 1.0
    return masks


def dice_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pred_flat = pred.sigmoid().flatten(1)
    target_flat = target.flatten(1)
    inter = (pred_flat * target_flat).sum(1)
    return 1.0 - (2.0 * inter + 1.0) / (pred_flat.sum(1) + target_flat.sum(1) + 1.0)


def tracking_loss(pred_masks_logits: torch.Tensor,
                  gt_masks: torch.Tensor) -> torch.Tensor:
    """
    Args:
        pred_masks_logits: [T, 1, H_pred, W_pred] raw logits
        gt_masks:          [T, 1, H_gt, W_gt] binary 0/1
    """
    # Resize GT to match prediction resolution
    if pred_masks_logits.shape[-2:] != gt_masks.shape[-2:]:
        gt_masks = F.interpolate(
            gt_masks.float(), size=pred_masks_logits.shape[-2:],
            mode="nearest",
        )
    bce = F.binary_cross_entropy_with_logits(pred_masks_logits, gt_masks, reduction="none")
    bce = bce.mean()
    d = dice_loss(pred_masks_logits, gt_masks).mean()
    return bce + d


# ---------------------------------------------------------------------------
# Model helpers
# ---------------------------------------------------------------------------

def load_pretrained_tracker(device: str) -> nn.Module:
    """Build tracker with backbone and load base facebook/sam3 weights."""
    tracker = build_tracker(apply_temporal_disambiguation=True, with_backbone=True)

    ckpt_path = download_ckpt_from_hf()
    base_sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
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
    print(f"Base weights loaded: {len(mapped) - len(unexpected)} ok, "
          f"{len(missing)} missing, {len(unexpected)} unexpected")

    tracker = tracker.to(device)
    return tracker


def _set_training_attrs(tracker: nn.Module):
    """Set attributes the tracker base checks in training mode but that
    ``build_tracker`` never initialises (they come from Hydra configs
    during official training)."""
    tracker.teacher_force_obj_scores_for_mem = False
    tracker.prob_to_dropout_spatial_mem = 0.0
    tracker.rng = random.Random(42)


def freeze_backbone(tracker: nn.Module):
    """Freeze the vision backbone; train everything else."""
    _set_training_attrs(tracker)
    frozen, trained = 0, 0
    for name, param in tracker.named_parameters():
        if name.startswith("backbone."):
            param.requires_grad = False
            frozen += 1
        else:
            param.requires_grad = True
            trained += 1
    print(f"Parameters — frozen (backbone): {frozen}, trainable: {trained}")


def xywh_norm_to_xyxy_model(bbox: torch.Tensor, image_size: int) -> torch.Tensor:
    """[cx, cy, w, h] normalised → [x1, y1, x2, y2] in model pixel space."""
    cx, cy, w, h = bbox
    return torch.tensor([
        (cx - w / 2) * image_size,
        (cy - h / 2) * image_size,
        (cx + w / 2) * image_size,
        (cy + h / 2) * image_size,
    ])


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train_one_epoch(tracker, loader, optimizer, scaler, device, epoch, grad_accum):
    tracker.train()
    total_loss = 0.0
    n_batches = 0

    pbar = tqdm(loader, desc=f"Epoch {epoch}")
    optimizer.zero_grad(set_to_none=True)

    for step, (frames, bboxes_norm, gt_masks) in enumerate(pbar):
        # frames: [T, 3, H, W],  bboxes_norm: [T, 4],  gt_masks: [T, 1, H, W]
        frames = frames.to(device)
        bboxes_norm = bboxes_norm.to(device)
        gt_masks = gt_masks.to(device)
        T = frames.shape[0]
        image_size = frames.shape[-1]

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            # 1. Extract backbone features (frozen, but still need forward)
            with torch.no_grad():
                backbone_out = tracker.forward_image(frames)

            _, vision_feats, vision_pos_embeds, feat_sizes = \
                tracker._prepare_backbone_features(backbone_out)

            # 2. Build first-frame box prompt (in model pixel space)
            box = xywh_norm_to_xyxy_model(bboxes_norm[0], image_size).to(device)
            box_coords = box.reshape(1, 2, 2)  # [1, 2, 2]
            box_labels = torch.tensor([[2, 3]], dtype=torch.int32, device=device)
            point_inputs = {
                "point_coords": box_coords.unsqueeze(0),  # [B=1, 1, 2, 2] → need [B, P, 2]
                "point_labels": box_labels.unsqueeze(0),
            }
            # Flatten the two box points into points dim: [1, 2, 2]
            point_inputs = {
                "point_coords": box_coords,   # [1, 2, 2]
                "point_labels": box_labels,    # [1, 2]
            }

            # 3. Track through all frames
            output_dict = {
                "cond_frame_outputs": {},
                "non_cond_frame_outputs": {},
            }
            all_pred_masks = []
            for t in range(T):
                cur_feats = [x[:, t:t+1] for x in vision_feats]       # [(HW, 1, C)]
                cur_pos = [x[:, t:t+1] for x in vision_pos_embeds]
                cur_image = frames[t:t+1]                              # [1, 3, H, W]

                current_out = tracker.track_step(
                    frame_idx=t,
                    is_init_cond_frame=(t == 0),
                    current_vision_feats=cur_feats,
                    current_vision_pos_embeds=cur_pos,
                    feat_sizes=feat_sizes,
                    image=cur_image,
                    point_inputs=point_inputs if t == 0 else None,
                    mask_inputs=None,
                    output_dict=output_dict,
                    num_frames=T,
                    run_mem_encoder=True,
                )
                output_dict["cond_frame_outputs" if t == 0
                             else "non_cond_frame_outputs"][t] = current_out
                # pred_masks_high_res: [1, 1, H, W]
                all_pred_masks.append(current_out["pred_masks_high_res"])

            pred_masks = torch.cat(all_pred_masks, dim=0)  # [T, 1, H, W]
            loss = tracking_loss(pred_masks, gt_masks) / grad_accum

        scaler.scale(loss).backward()

        if (step + 1) % grad_accum == 0 or (step + 1) == len(loader):
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(
                [p for p in tracker.parameters() if p.requires_grad], 0.1,
            )
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        total_loss += loss.item() * grad_accum
        n_batches += 1
        pbar.set_postfix(loss=f"{total_loss / n_batches:.4f}")

    return total_loss / max(n_batches, 1)


@torch.no_grad()
def validate(tracker, loader, device):
    tracker.eval()
    total_loss = 0.0
    n = 0
    for frames, bboxes_norm, gt_masks in tqdm(loader, desc="  Val"):
        frames = frames.to(device)
        bboxes_norm = bboxes_norm.to(device)
        gt_masks = gt_masks.to(device)
        T = frames.shape[0]
        image_size = frames.shape[-1]

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            backbone_out = tracker.forward_image(frames)
            _, vision_feats, vision_pos_embeds, feat_sizes = \
                tracker._prepare_backbone_features(backbone_out)

            box = xywh_norm_to_xyxy_model(bboxes_norm[0], image_size).to(device)
            point_inputs = {
                "point_coords": box.reshape(1, 2, 2),
                "point_labels": torch.tensor([[2, 3]], dtype=torch.int32, device=device),
            }

            output_dict = {"cond_frame_outputs": {}, "non_cond_frame_outputs": {}}
            all_pred = []
            for t in range(T):
                cur_feats = [x[:, t:t+1] for x in vision_feats]
                cur_pos = [x[:, t:t+1] for x in vision_pos_embeds]
                current_out = tracker.track_step(
                    frame_idx=t,
                    is_init_cond_frame=(t == 0),
                    current_vision_feats=cur_feats,
                    current_vision_pos_embeds=cur_pos,
                    feat_sizes=feat_sizes,
                    image=frames[t:t+1],
                    point_inputs=point_inputs if t == 0 else None,
                    mask_inputs=None,
                    output_dict=output_dict,
                    num_frames=T,
                    run_mem_encoder=True,
                )
                output_dict["cond_frame_outputs" if t == 0
                             else "non_cond_frame_outputs"][t] = current_out
                all_pred.append(current_out["pred_masks_high_res"])

            pred = torch.cat(all_pred, dim=0)
            loss = tracking_loss(pred, gt_masks)

        total_loss += loss.item()
        n += 1
    return total_loss / max(n, 1)


# ---------------------------------------------------------------------------
# Checkpoint helpers
# ---------------------------------------------------------------------------

def save_checkpoint(tracker, optimizer, scaler, epoch, loss, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    # Only save trainable parameters to keep checkpoint small
    trainable_sd = {
        k: v for k, v in tracker.state_dict().items()
        if not k.startswith("backbone.")
    }
    torch.save({
        "model": trainable_sd,
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict(),
        "epoch": epoch,
        "loss": loss,
    }, path)
    print(f"  Saved checkpoint ({len(trainable_sd)} params): {path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description="Fine-tune SAM3 tracker on wildfire smoke sequences.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--data-root", type=str, default=str(PROJECT_ROOT / "data"))
    p.add_argument("--output-dir", type=str, default=str(PROJECT_ROOT / "sam3_tracker_outputs"))
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--wd", type=float, default=0.01)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--max-seq-len", type=int, default=8,
                   help="Max frames per sequence (longer ones are sub-sampled)")
    p.add_argument("--val-freq", type=int, default=5, help="Validate every N epochs")
    p.add_argument("--save-freq", type=int, default=5, help="Save checkpoint every N epochs")
    p.add_argument("--resume", type=str, default=None, help="Resume from checkpoint")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # ----- model ----------------------------------------------------------
    tracker = load_pretrained_tracker(device)
    freeze_backbone(tracker)
    apply_training_patches(tracker)

    # ----- data -----------------------------------------------------------
    train_ds = WildfireSequenceDataset(
        csv_path=os.path.join(args.data_root, "train", "dataset.csv"),
        root_dir=os.path.join(args.data_root, "train"),
        max_seq_len=args.max_seq_len,
    )
    val_ds = WildfireSequenceDataset(
        csv_path=os.path.join(args.data_root, "val", "dataset.csv"),
        root_dir=os.path.join(args.data_root, "val"),
        max_seq_len=args.max_seq_len,
    )
    train_loader = DataLoader(
        train_ds, batch_size=1, shuffle=True, num_workers=4,
        collate_fn=collate_single, pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=1, shuffle=False, num_workers=2,
        collate_fn=collate_single, pin_memory=True,
    )
    print(f"Train: {len(train_ds)} sequences,  Val: {len(val_ds)} sequences")

    # ----- optimiser ------------------------------------------------------
    trainable_params = [p for p in tracker.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.wd)
    scaler = torch.amp.GradScaler("cuda")

    start_epoch = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        missing, unexpected = tracker.load_state_dict(ckpt["model"], strict=False)
        optimizer.load_state_dict(ckpt["optimizer"])
        scaler.load_state_dict(ckpt["scaler"])
        start_epoch = ckpt["epoch"]
        print(f"Resumed from epoch {start_epoch} ({args.resume})")

    # ----- LR schedule: cosine with warmup --------------------------------
    warmup_epochs = min(2, args.epochs // 5)
    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return (epoch + 1) / (warmup_epochs + 1)
        progress = (epoch - warmup_epochs) / max(args.epochs - warmup_epochs, 1)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    for _ in range(start_epoch):
        scheduler.step()

    # ----- training -------------------------------------------------------
    ckpt_dir = os.path.join(args.output_dir, "checkpoints")
    print(f"\n{'='*60}")
    print("SAM3 Tracker Fine-tuning — Wildfire Smoke")
    print(f"{'='*60}")
    print(f"  Epochs:      {args.epochs}")
    print(f"  LR:          {args.lr}")
    print(f"  Grad accum:  {args.grad_accum}")
    print(f"  Max seq len: {args.max_seq_len}")
    print(f"  Output:      {args.output_dir}")
    print(f"{'='*60}\n")

    best_val = float("inf")
    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()
        train_loss = train_one_epoch(
            tracker, train_loader, optimizer, scaler, device, epoch + 1, args.grad_accum,
        )
        scheduler.step()
        elapsed = time.time() - t0
        lr_now = scheduler.get_last_lr()[0]
        print(f"  Epoch {epoch+1}/{args.epochs} — "
              f"train_loss={train_loss:.4f}  lr={lr_now:.2e}  time={elapsed:.0f}s")

        # Validation
        if (epoch + 1) % args.val_freq == 0 or (epoch + 1) == args.epochs:
            val_loss = validate(tracker, val_loader, device)
            print(f"  val_loss={val_loss:.4f}")
            if val_loss < best_val:
                best_val = val_loss
                save_checkpoint(tracker, optimizer, scaler, epoch + 1, val_loss,
                                os.path.join(ckpt_dir, "best.pt"))

        # Periodic save
        if (epoch + 1) % args.save_freq == 0:
            save_checkpoint(tracker, optimizer, scaler, epoch + 1, train_loss,
                            os.path.join(ckpt_dir, f"epoch_{epoch+1}.pt"))

    # Final save
    save_checkpoint(tracker, optimizer, scaler, args.epochs, train_loss,
                    os.path.join(ckpt_dir, "last.pt"))
    print("\nDone.")


if __name__ == "__main__":
    main()
