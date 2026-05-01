"""Tests for the SAM3 wildfire training launcher."""

import os
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from omegaconf import OmegaConf, read_write

# Ensure the project root is on sys.path so we can import the scripts
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.train_sam3_direct import (
    DEFAULT_CONFIG,
    PROJECT_ROOT as SCRIPT_PROJECT_ROOT,
    _coco_annotation_is_valid,
    ensure_coco_annotations,
    load_config,
    parse_args,
    register_omegaconf_resolvers,
)


# ---------------------------------------------------------------------------
# Resolver registration
# ---------------------------------------------------------------------------


class TestResolverRegistration:
    """Verify that all SAM3-required resolvers are registered."""

    EXPECTED_RESOLVERS = [
        "times", "add", "subtract", "divide", "pow",
        "range", "int", "ceil_int", "merge", "string",
    ]

    @pytest.mark.parametrize("name", EXPECTED_RESOLVERS)
    def test_resolver_registered(self, name):
        register_omegaconf_resolvers()
        assert OmegaConf.has_resolver(name)

    def test_times_resolver_values(self):
        register_omegaconf_resolvers()
        cfg = OmegaConf.create({"a": 3, "b": 4, "c": "${times:${a},${b}}"})
        assert cfg.c == 12

    def test_times_float(self):
        register_omegaconf_resolvers()
        cfg = OmegaConf.create({"lr": 8e-4, "scale": 0.1, "result": "${times:${lr},${scale}}"})
        assert cfg.result == pytest.approx(8e-5)

    def test_add_resolver(self):
        register_omegaconf_resolvers()
        cfg = OmegaConf.create({"a": 10, "b": 5, "c": "${add:${a},${b}}"})
        assert cfg.c == 15

    def test_subtract_resolver(self):
        register_omegaconf_resolvers()
        cfg = OmegaConf.create({"a": 10, "b": 3, "c": "${subtract:${a},${b}}"})
        assert cfg.c == 7

    def test_divide_resolver(self):
        register_omegaconf_resolvers()
        cfg = OmegaConf.create({"a": 10, "b": 4, "c": "${divide:${a},${b}}"})
        assert cfg.c == pytest.approx(2.5)

    def test_string_resolver(self):
        register_omegaconf_resolvers()
        cfg = OmegaConf.create({"n": 42, "s": "${string:${n}}"})
        assert cfg.s == "42"

    def test_idempotent(self):
        """Calling register twice should not raise."""
        register_omegaconf_resolvers()
        register_omegaconf_resolvers()


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------


class TestLoadConfig:
    def test_loads_default_config(self):
        if not DEFAULT_CONFIG.exists():
            pytest.skip("Default config not present (sam3 not cloned)")
        cfg = load_config(DEFAULT_CONFIG, num_gpus=1, num_nodes=1)
        assert cfg.launcher.gpus_per_node == 1
        assert cfg.launcher.num_nodes == 1

    def test_gpu_override(self):
        if not DEFAULT_CONFIG.exists():
            pytest.skip("Default config not present")
        cfg = load_config(DEFAULT_CONFIG, num_gpus=4, num_nodes=1)
        assert cfg.launcher.gpus_per_node == 4

    def test_lr_resolves_correctly(self):
        """lr_transformer = times(8e-4, lr_scale=0.1) = 8e-5"""
        if not DEFAULT_CONFIG.exists():
            pytest.skip("Default config not present")
        cfg = load_config(DEFAULT_CONFIG, num_gpus=1, num_nodes=1)
        assert cfg.scratch.lr_transformer == pytest.approx(8e-5)
        assert cfg.scratch.lr_vision_backbone == pytest.approx(2.5e-5)
        assert cfg.scratch.lr_language_backbone == pytest.approx(5e-6)

    def test_paths_section_present(self):
        if not DEFAULT_CONFIG.exists():
            pytest.skip("Default config not present")
        cfg = load_config(DEFAULT_CONFIG, num_gpus=1, num_nodes=1)
        assert "dataset_root" in cfg.paths
        assert "bpe_path" in cfg.paths

    def test_model_loads_pretrained(self):
        """Config should explicitly enable HF checkpoint download for fine-tuning."""
        if not DEFAULT_CONFIG.exists():
            pytest.skip("Default config not present")
        cfg = load_config(DEFAULT_CONFIG, num_gpus=1, num_nodes=1)
        assert cfg.trainer.model.load_from_HF is True


# ---------------------------------------------------------------------------
# ensure_coco_annotations
# ---------------------------------------------------------------------------


class TestCocoAnnotationIsValid:
    def test_nonexistent_file(self, tmp_path):
        assert _coco_annotation_is_valid(tmp_path / "nope.json") is False

    def test_empty_json_object(self, tmp_path):
        p = tmp_path / "empty.json"
        p.write_text("{}")
        assert _coco_annotation_is_valid(p) is False

    def test_empty_images_list(self, tmp_path):
        import json
        p = tmp_path / "empty_imgs.json"
        p.write_text(json.dumps({"images": [], "annotations": [], "categories": []}))
        assert _coco_annotation_is_valid(p) is False

    def test_valid_annotation(self, tmp_path):
        import json
        p = tmp_path / "valid.json"
        data = {
            "images": [{"id": 1, "file_name": "a.jpg", "height": 100, "width": 100}],
            "annotations": [{"id": 1, "image_id": 1, "category_id": 0, "bbox": [0, 0, 10, 10], "area": 100, "iscrowd": 0}],
            "categories": [{"id": 0, "name": "smoke"}],
        }
        p.write_text(json.dumps(data))
        assert _coco_annotation_is_valid(p) is True

    def test_corrupt_json(self, tmp_path):
        p = tmp_path / "bad.json"
        p.write_text("not json at all {{{")
        assert _coco_annotation_is_valid(p) is False


class TestEnsureCocoAnnotations:
    def _write_valid_annotation(self, path):
        import json
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "images": [{"id": 1, "file_name": "a.jpg", "height": 100, "width": 100}],
            "annotations": [],
            "categories": [{"id": 0, "name": "smoke"}],
        }
        path.write_text(json.dumps(data))

    def test_skips_when_valid_annotations_exist(self, tmp_path):
        coco_dir = tmp_path / "coco_annotations"
        coco_dir.mkdir()
        self._write_valid_annotation(coco_dir / "train_annotations.json")
        self._write_valid_annotation(coco_dir / "val_annotations.json")
        ensure_coco_annotations(tmp_path)

    def test_regenerates_empty_annotations(self, tmp_path):
        """Empty annotation files should be regenerated, not silently accepted."""
        import json
        from tests.test_convert_yolo_to_coco import _create_fake_split

        for split in ("train", "val"):
            _create_fake_split(tmp_path / split, num_images=2, annotations_per_image=1)

        coco_dir = tmp_path / "coco_annotations"
        coco_dir.mkdir()
        (coco_dir / "train_annotations.json").write_text(
            json.dumps({"images": [], "annotations": [], "categories": []})
        )
        (coco_dir / "val_annotations.json").write_text(
            json.dumps({"images": [], "annotations": [], "categories": []})
        )

        ensure_coco_annotations(tmp_path, query_text="smoke")

        with open(coco_dir / "train_annotations.json") as f:
            data = json.load(f)
        assert len(data["images"]) == 2

    def test_raises_on_empty_dataset(self, tmp_path):
        """Conversion on a dataset with no images should raise."""
        for split in ("train", "val"):
            (tmp_path / split / "images").mkdir(parents=True)
            (tmp_path / split / "labels").mkdir(parents=True)
        with pytest.raises(RuntimeError, match="empty train annotations"):
            ensure_coco_annotations(tmp_path, query_text="smoke")


# ---------------------------------------------------------------------------
# CLI arg parsing
# ---------------------------------------------------------------------------


class TestParseArgs:
    def test_defaults(self):
        with patch("sys.argv", ["train_sam3_direct.py"]):
            args = parse_args()
        assert args.num_gpus == 1
        assert args.num_nodes == 1
        assert args.skip_conversion is False
        assert args.query_text == "smoke"

    def test_custom_gpus(self):
        with patch("sys.argv", ["train_sam3_direct.py", "--num-gpus", "4"]):
            args = parse_args()
        assert args.num_gpus == 4

    def test_custom_config(self):
        with patch("sys.argv", ["train_sam3_direct.py", "--config", "/tmp/my.yaml"]):
            args = parse_args()
        assert args.config == "/tmp/my.yaml"

    def test_skip_conversion_flag(self):
        with patch("sys.argv", ["train_sam3_direct.py", "--skip-conversion"]):
            args = parse_args()
        assert args.skip_conversion is True


# ---------------------------------------------------------------------------
# Misc sanity checks
# ---------------------------------------------------------------------------


class TestProjectConstants:
    def test_project_root_exists(self):
        assert SCRIPT_PROJECT_ROOT.exists()

    def test_default_config_path_is_yaml(self):
        assert DEFAULT_CONFIG.suffix == ".yaml"
