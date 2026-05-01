#!/usr/bin/env python3
"""
FastAPI server for the data engine UI.

Run with:  uv run python data_engine_server.py
Open:      http://127.0.0.1:8000
"""

import csv
import os
import sys
import tempfile
import uuid
from collections import defaultdict
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from PIL import Image
from pydantic import BaseModel

APP_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(APP_DIR))
sys.path.insert(0, PROJECT_ROOT)

from wildfire_data_engine.app.data_engine import DataEngine  # noqa: E402


IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp")
STATIC_DIR = os.path.join(APP_DIR, "static")


# ---------------------------------------------------------------------------
# Engine + sequence registry
# ---------------------------------------------------------------------------

_engine: DataEngine | None = None
_sequences: dict[str, dict] = {}   # seq_id -> {"frames": [...], "name": str}
_runs: dict[str, str] = {}         # run_id -> out_dir


def get_engine() -> DataEngine:
    global _engine
    if _engine is None:
        _engine = DataEngine()
    return _engine


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------

class LoadReq(BaseModel):
    # Either a CSV file with columns (image_path, sequence_id) or a directory
    # whose immediate subfolders each hold the frames of one sequence.
    path: str


class AnnotateReq(BaseModel):
    seq_id: str
    points: list[list[float]]   # [[x_pixel, y_pixel, label], ...]
    tracker_score_min: float = 0.0
    area_ratio_min: float = 0.2
    area_ratio_max: float = 5.0
    out_dir: str | None = None


# ---------------------------------------------------------------------------
# Sequence loading
# ---------------------------------------------------------------------------

def _register_sequence(name: str, frames: list[str]) -> dict | None:
    if not frames:
        return None
    try:
        im = Image.open(frames[0])
        width, height = im.size
    except Exception as e:
        raise HTTPException(400, f"Could not open first frame of '{name}': {e}")
    seq_id = uuid.uuid4().hex[:8]
    _sequences[seq_id] = {"frames": frames, "name": name}
    return {
        "seq_id": seq_id,
        "name": name,
        "n_frames": len(frames),
        "width": width,
        "height": height,
        "first_frame_url": f"/frames/{seq_id}/0",
    }


def _load_from_csv(csv_path: Path) -> list[dict]:
    base = csv_path.parent
    groups: dict[str, list[str]] = defaultdict(list)
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        if "image_path" not in fields or "sequence_id" not in fields:
            raise HTTPException(
                400,
                "CSV must contain 'image_path' and 'sequence_id' columns.",
            )
        for row in reader:
            img = (row.get("image_path") or "").strip()
            seq = (row.get("sequence_id") or "").strip()
            if not img or not seq:
                continue
            p = Path(img)
            if not p.is_absolute():
                p = (base / p).resolve()
            groups[seq].append(str(p))

    if not groups:
        raise HTTPException(400, f"No rows in {csv_path}.")

    sequences = []
    for name in sorted(groups):
        info = _register_sequence(name, sorted(groups[name]))
        if info is not None:
            sequences.append(info)
    return sequences


def _load_from_directory(root: Path) -> list[dict]:
    subdirs = sorted(p for p in root.iterdir() if p.is_dir())
    sequences = []
    for sub in subdirs:
        frames = sorted(
            str(sub / f) for f in os.listdir(sub)
            if f.lower().endswith(IMAGE_EXTS)
        )
        info = _register_sequence(sub.name, frames)
        if info is not None:
            sequences.append(info)

    if sequences:
        return sequences

    # Fallback: flat folder of images is treated as a single sequence.
    frames = sorted(
        str(root / f) for f in os.listdir(root)
        if f.lower().endswith(IMAGE_EXTS)
    )
    info = _register_sequence(root.name, frames)
    if info is not None:
        return [info]

    raise HTTPException(
        400,
        f"No sequences found in {root}: expected subfolders of images, "
        "or a flat folder of images, or a CSV with image_path/sequence_id.",
    )


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(title="SAM3 Data Engine")


@app.get("/", response_class=HTMLResponse)
def index():
    p = os.path.join(STATIC_DIR, "data_engine.html")
    if not os.path.exists(p):
        raise HTTPException(500, f"Missing {p}")
    with open(p) as f:
        return f.read()


@app.post("/api/load_sequences")
def load_sequences(req: LoadReq):
    """Register one or more sequences from a CSV manifest or a folder.

    Accepts:
      * a CSV file with columns ``image_path`` and ``sequence_id`` (rows are
        grouped by ``sequence_id``; relative ``image_path`` values are
        resolved against the CSV's directory), or
      * a directory whose immediate subdirectories each hold the frames of
        one sequence (the subfolder name becomes the sequence name).

    A flat folder of images is accepted as a single sequence for
    convenience.
    """
    p = Path(os.path.abspath(os.path.expanduser(req.path)))
    if not p.exists():
        raise HTTPException(404, f"Path does not exist: {p}")

    if p.is_file():
        if p.suffix.lower() != ".csv":
            raise HTTPException(
                400,
                f"File path must be a .csv manifest; got {p.name}.",
            )
        sequences = _load_from_csv(p)
    elif p.is_dir():
        sequences = _load_from_directory(p)
    else:
        raise HTTPException(400, f"Unsupported path: {p}")

    if not sequences:
        raise HTTPException(400, f"No sequences loaded from {p}.")

    return {"source": str(p), "sequences": sequences}


@app.get("/frames/{seq_id}/{idx}")
def get_frame(seq_id: str, idx: int):
    seq = _sequences.get(seq_id)
    if seq is None or idx < 0 or idx >= len(seq["frames"]):
        raise HTTPException(404)
    return FileResponse(seq["frames"][idx])


@app.get("/masks/{run_id}/{filename}")
def get_mask(run_id: str, filename: str):
    out_dir = _runs.get(run_id)
    if out_dir is None:
        raise HTTPException(404)
    p = os.path.join(out_dir, "masks", filename)
    if not os.path.exists(p):
        raise HTTPException(404)
    return FileResponse(p)


@app.post("/api/annotate")
def annotate(req: AnnotateReq):
    seq = _sequences.get(req.seq_id)
    if seq is None:
        raise HTTPException(404, "Unknown sequence")
    pts = [(float(p[0]), float(p[1]), int(p[2])) for p in req.points]
    if not pts or not any(p[2] == 1 for p in pts):
        raise HTTPException(400, "Need at least one positive point.")

    out_dir = req.out_dir or os.path.join(tempfile.gettempdir(),
                                          f"de_run_{uuid.uuid4().hex[:8]}")
    os.makedirs(out_dir, exist_ok=True)

    results = get_engine().annotate_sequence(
        frame_paths=seq["frames"],
        first_points=pts,
        out_dir=out_dir,
        tracker_score_min=req.tracker_score_min,
        area_ratio_min=req.area_ratio_min,
        area_ratio_max=req.area_ratio_max,
    )

    run_id = uuid.uuid4().hex[:8]
    _runs[run_id] = out_dir

    payload = []
    for r in results:
        payload.append({
            "frame_idx": r.frame_idx,
            "frame_url": f"/frames/{req.seq_id}/{r.frame_idx}",
            "mask_url": f"/masks/{run_id}/{r.frame_idx:05d}.png",
            "bbox": r.bbox_xyxy,
            "tracker_score": r.tracker_score,
            "mask_area": r.mask_area,
            "area_ratio": r.area_ratio,
            "needs_review": r.needs_review,
        })

    return {
        "run_id": run_id,
        "out_dir": out_dir,
        "annotations_csv": os.path.join(out_dir, "annotations.csv"),
        "results": payload,
    }


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
