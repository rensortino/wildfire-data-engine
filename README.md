# SAM3 Tracking Engine

A SAM3-based video data engine plus the tracking and tracker-fine-tuning code
that surrounds it. Three pieces:

1. **Data engine** — given a video sequence and a few clicks on the first
   frame, propagate a smoke (or any object) mask through every frame.
   Available as a CLI and a FastAPI + HTML web app with left-click /
   right-click point prompts and a two-pane review viewer.
2. **Tracking** — wrappers around SAM3's tracker for inference on image
   sequences (with optional cropping strategies for high-resolution input).
3. **Tracker fine-tuning** — three training scripts plus a config for
   fine-tuning the SAM3 tracker on bbox or mask supervision, with the
   teacher-forcing patches needed to keep `object_score_logits` from
   collapsing the gradient.

## Setup

```bash
uv sync
```

### Vendor SAM3

This repo depends on Meta's [SAM3](https://github.com/facebookresearch/sam3)
codebase, which is **not** vendored. Clone it next to the source files so
that `from sam3.model_builder import …` works:

```bash
git clone https://github.com/facebookresearch/sam3.git
```

The training and inference scripts add `./sam3` to `sys.path` automatically.

## Quickstart — data engine

CLI:

```bash
uv run python -m wildfire_data_engine.app.data_engine \
    --sequence-dir /path/to/frames \
    --first-points "703,322,1 250,400,0" \
    --out-dir /tmp/labels
```

Web UI (FastAPI + canvas, left/right click for point labels):

```bash
uv run python -m wildfire_data_engine.app.data_engine_server
# open http://127.0.0.1:8000
```

## Quickstart — tracker fine-tuning

```bash
uv run python -m scripts.train_sam3_tracker \
    --train-csv data/train/dataset.csv \
    --val-csv   data/val/dataset.csv \
    --out-dir   sam3_tracker_outputs/run1 \
    --epochs    20 --save-freq 1
```

See `python -m scripts.train_sam3_tracker --help` for the full flag set, and
`README_FREEZING.md` for which parameters to freeze in different scenarios.

## Scripts

All scripts live under [scripts/](scripts/) and are run with `uv run python -m
scripts.<name>` (the `-m` form ensures the project root is on `sys.path` so
the `sam3` and `wildfire_data_engine` imports resolve). Pass `--help` to any
script for the full flag list.

### Detector fine-tuning

[`train_sam3_direct.py`](scripts/train_sam3_direct.py) — fine-tune the SAM3
detector on the wildfire smoke dataset. Handles YOLO→COCO conversion,
OmegaConf resolver registration, and single-node DDP launch.

```bash
uv run python -m scripts.train_sam3_direct --num-gpus 1
uv run python -m scripts.train_sam3_direct --num-gpus 2 --config path/to/config.yaml
```

[`train_sam3_freezing.py`](scripts/train_sam3_freezing.py) — same as above
but uses `TrainerWithFreezing` to freeze configurable parts of the network
(backbones, geometry encoder, …) while training the rest.

```bash
uv run python -m scripts.train_sam3_freezing --num-gpus 1
```

### Tracker fine-tuning

[`train_sam3_tracker.py`](scripts/train_sam3_tracker.py) — fine-tune the
SAM3 *tracker* on video sequences with bbox or mask supervision. See
[README_FREEZING.md](README_FREEZING.md) for which parameters to freeze in
different scenarios.

```bash
uv run python -m scripts.train_sam3_tracker \
    --train-csv data/train/dataset.csv \
    --val-csv   data/val/dataset.csv \
    --out-dir   sam3_tracker_outputs/run1 \
    --epochs    20 --save-freq 1
# resume from a checkpoint
uv run python -m scripts.train_sam3_tracker --resume checkpoints/tracker_ep10.pt
```

### Mask generation

[`generate_smoke_masks.py`](scripts/generate_smoke_masks.py) — run the
fine-tuned detector over an annotated dataset, prompted with the text query
`"smoke"` plus each frame's GT bbox, and write 1-bit PNG masks alongside
`images/`. Updates `dataset.csv` with a `mask_path` column so downstream
trainers can use real masks instead of bbox proxies.

```bash
uv run python -m scripts.generate_smoke_masks                          # both splits
uv run python -m scripts.generate_smoke_masks --splits val             # val only
uv run python -m scripts.generate_smoke_masks --checkpoint path.pt     # custom ckpt
```

### Tracking inference

[`run_tracking.py`](scripts/run_tracking.py) — run the SAM3 tracker over an
image sequence. The first frame's YOLO bbox is used as the prompt;
remaining labels (if present) are drawn for comparison. Accepts either a
single-file YOLO label or a per-frame label directory.

```bash
uv run python -m scripts.run_tracking \
    --images-dir /path/to/frames \
    --labels     /path/to/labels.txt \
    --output-dir /tmp/tracked
```

[`sam_tracking_cropped.py`](scripts/sam_tracking_cropped.py) — evaluation
harness that crops each frame around the bbox to 1008×1008 before tracking.
Three crop strategies (`balanced`, `padded`, `resize`) tuned for
high-resolution inputs.

```bash
uv run python -m scripts.sam_tracking_cropped --csv-path data/val_dataset/sampled.csv
uv run python -m scripts.sam_tracking_cropped --crop-method padded --target-size 1008
```

### Visualization

[`visualize_tracking.py`](scripts/visualize_tracking.py) — render a grid of
frames with predictions (orange) and ground truth (blue) bboxes. Either
reads a previously-saved JSON of results or runs the tracker on-the-fly.

```bash
# list all available sequences in a results file
uv run python -m scripts.visualize_tracking --json results.json --list
# render one sequence to PNG
uv run python -m scripts.visualize_tracking \
    --json results.json --sequence seq_0042 --output viz.png
# run tracker on-the-fly (no --json)
uv run python -m scripts.visualize_tracking \
    --csv data/val_dataset/dataset.csv --sequence seq_0042 --output viz.png
```

## Output format (data engine)

Per run:

- `out_dir/masks/{NNNNN}.png` — binary mask, full frame resolution.
- `out_dir/annotations.csv` — columns: `frame_idx, image_path, mask_path,
   bbox_xyxy, tracker_score, mask_area, area_ratio, needs_review`.

`needs_review = True` when the tracker reports a negative
`object_score_logits` or the mask area shrinks/grows beyond the configured
ratio bounds.
