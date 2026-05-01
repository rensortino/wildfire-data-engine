"""
Training launcher for fine-tuning SAM3 on the wildfire smoke detection dataset.

Handles YOLO-to-COCO annotation conversion, OmegaConf resolver registration,
Hydra config loading, and single-node distributed training launch.

Usage:
    python train_sam3_direct.py --num-gpus 1
    python train_sam3_direct.py --num-gpus 2 --config path/to/config.yaml
"""

import argparse
import math
import os
import random
import sys
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf, read_write


def register_omegaconf_resolvers():
    """Register the OmegaConf resolvers required by SAM3 configs.

    Must be called before any Hydra compose / OmegaConf resolve.
    Mirrors sam3.train.utils.train_utils.register_omegaconf_resolvers
    so the config can be loaded without importing the full SAM3 stack first.
    """
    def _safe_register(name, fn):
        if not OmegaConf.has_resolver(name):
            OmegaConf.register_new_resolver(name, fn)

    _safe_register("times", lambda *args: np.prod(np.array(args)).item())
    _safe_register("add", lambda x, y: x + y)
    _safe_register("subtract", lambda x, y: x - y)
    _safe_register("divide", lambda x, y: x / y)
    _safe_register("pow", lambda x, y: x ** y)
    _safe_register("range", lambda x: list(range(x)))
    _safe_register("int", lambda x: int(x))
    _safe_register("ceil_int", lambda x: int(math.ceil(x)))
    _safe_register("merge", lambda *x: OmegaConf.merge(*x))
    _safe_register("string", lambda x: str(x))


register_omegaconf_resolvers()

import torch
import torch.multiprocessing as mp
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = PROJECT_ROOT / "sam3" / "sam3" / "train" / "configs" / "wildfire_train.yaml"
BPE_PATH = PROJECT_ROOT / "sam3" / "sam3" / "assets" / "bpe_simple_vocab_16e6.txt.gz"


def _coco_annotation_is_valid(path: Path) -> bool:
    """Return True if *path* is a COCO JSON with at least one image entry."""
    if not path.exists():
        return False
    import json
    try:
        with open(path) as f:
            data = json.load(f)
        return len(data.get("images", [])) > 0
    except (json.JSONDecodeError, KeyError):
        return False


def ensure_coco_annotations(data_root: Path, query_text: str = "smoke"):
    """Run YOLO-to-COCO conversion if annotation JSONs are missing or empty."""
    coco_dir = data_root / "coco_annotations"
    train_ann = coco_dir / "train_annotations.json"
    val_ann = coco_dir / "val_annotations.json"

    if _coco_annotation_is_valid(train_ann) and _coco_annotation_is_valid(val_ann):
        print(f"COCO annotations already exist at {coco_dir}")
        return

    if train_ann.exists() or val_ann.exists():
        print("WARNING: Existing COCO annotations are empty or corrupt – regenerating.")

    print("Converting from YOLO to COCO format ...")
    from convert_yolo_to_coco import convert_yolo_to_coco
    convert_yolo_to_coco(
        data_root=str(data_root),
        output_dir=str(coco_dir),
        query_text=query_text,
    )

    if not _coco_annotation_is_valid(train_ann):
        raise RuntimeError(
            f"Conversion produced empty train annotations at {train_ann}. "
            f"Check that {data_root / 'train' / 'images'} contains images."
        )
    print("Conversion complete.\n")


def load_config(config_path: Path, num_gpus: int, num_nodes: int):
    """Load the Hydra/OmegaConf config from *config_path*.

    Returns the (unresolved) DictConfig so interpolation happens lazily when
    the Trainer actually reads the values.
    """
    config_dir = str(config_path.parent)
    config_name = config_path.stem

    with initialize_config_dir(config_dir=config_dir, version_base="1.2"):
        cfg = compose(config_name=config_name)

    with read_write(cfg):
        cfg.launcher.gpus_per_node = num_gpus
        cfg.launcher.num_nodes = num_nodes

    return cfg


def _single_proc_run(local_rank: int, main_port: int, cfg, world_size: int):
    """Entry-point executed inside each GPU worker."""
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = str(main_port)
    os.environ["RANK"] = str(local_rank)
    os.environ["LOCAL_RANK"] = str(local_rank)
    os.environ["WORLD_SIZE"] = str(world_size)

    trainer = instantiate(cfg.trainer, _recursive_=False)
    trainer.run()


def run_training(cfg):
    """Launch local (single-node) training with the given config."""
    num_proc = cfg.launcher.gpus_per_node
    main_port = random.randint(10000, 65000)

    if num_proc == 1:
        _single_proc_run(local_rank=0, main_port=main_port, cfg=cfg, world_size=num_proc)
    else:
        torch.multiprocessing.set_start_method("spawn", force=True)
        torch.multiprocessing.start_processes(
            _single_proc_run,
            args=(main_port, cfg, num_proc),
            nprocs=num_proc,
            start_method="spawn",
        )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Fine-tune SAM3 on the wildfire smoke detection dataset",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config", type=str, default=str(DEFAULT_CONFIG),
        help="Path to the Hydra YAML config",
    )
    parser.add_argument(
        "--data-root", type=str, default=str(PROJECT_ROOT / "data"),
        help="Root directory of the wildfire dataset",
    )
    parser.add_argument("--num-gpus", type=int, default=1, help="GPUs per node")
    parser.add_argument("--num-nodes", type=int, default=1, help="Number of nodes (local training only supports 1)")
    parser.add_argument(
        "--skip-conversion", action="store_true",
        help="Skip automatic YOLO-to-COCO conversion check",
    )
    parser.add_argument(
        "--query-text", type=str, default="smoke",
        help="Text query used for the COCO annotations",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    config_path = Path(args.config).resolve()
    data_root = Path(args.data_root).resolve()

    print("=" * 60)
    print("SAM3 Wildfire Training")
    print("=" * 60)
    print(f"  Config:    {config_path}")
    print(f"  Data root: {data_root}")
    print(f"  GPUs:      {args.num_gpus}")
    print("=" * 60)

    # --- pre-flight checks ---------------------------------------------------
    if not config_path.exists():
        print(f"ERROR: Config not found: {config_path}")
        return 1

    if not BPE_PATH.exists():
        print(f"ERROR: BPE tokenizer not found: {BPE_PATH}")
        return 1

    if not args.skip_conversion:
        ensure_coco_annotations(data_root, query_text=args.query_text)

    # --- load config & launch ------------------------------------------------
    cfg = load_config(config_path, num_gpus=args.num_gpus, num_nodes=args.num_nodes)
    run_training(cfg)
    return 0


if __name__ == "__main__":
    # Ensure sam3 is importable from the local checkout
    sam3_root = str(PROJECT_ROOT / "sam3")
    if sam3_root not in sys.path:
        sys.path.insert(0, sam3_root)

    sys.exit(main())
