"""Automated unit tests for validate_dataset.py.

Uses temporary synthetic YOLO datasets to verify that every structural, image,
geometric, quality, and leakage check fires accurately.

Run with:
    python3 -m unittest discover -s tests -v
"""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from validate_dataset import ValidationConfig, validate_dataset


def _make_img(path: Path, size=(300, 300), seed: int = 0, exif_orientation: int | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 256, size=(size[1], size[0], 3), dtype=np.uint8)
    im = Image.fromarray(arr, mode="RGB")
    if exif_orientation is not None:
        exif = im.getexif()
        exif[274] = exif_orientation
        im.save(path, "JPEG", exif=exif)
    else:
        im.save(path, "JPEG")


def _make_base_dataset(root: Path) -> Path:
    ds = root / "ds"
    for split in ("train", "val"):
        (ds / "images" / split).mkdir(parents=True, exist_ok=True)
        (ds / "labels" / split).mkdir(parents=True, exist_ok=True)
    (ds / "dataset.yaml").write_text(
        "path: .\ntrain: images/train\nval: images/val\nnc: 1\nnames:\n  0: gas_cylinder\n",
        encoding="utf-8",
    )
    _make_img(ds / "images/train/pos1.jpg", size=(300, 300), seed=101)
    (ds / "labels/train/pos1.txt").write_text("0 0.500000 0.500000 0.300000 0.400000\n", encoding="utf-8")

    _make_img(ds / "images/train/neg1.jpg", size=(300, 300), seed=202)
    (ds / "labels/train/neg1.txt").write_text("", encoding="utf-8")

    _make_img(ds / "images/val/pos2.jpg", size=(300, 300), seed=303)
    (ds / "labels/val/pos2.txt").write_text("0 0.400000 0.600000 0.250000 0.300000\n", encoding="utf-8")
    return ds


class ValidateDatasetTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="wasteer_val_test_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_clean_dataset_passes(self) -> None:
        ds = _make_base_dataset(self.tmp)
        report = validate_dataset(ds)
        self.assertEqual(report["status"], "PASS")
        self.assertEqual(report["counts"]["errors"], 0)
        self.assertEqual(report["counts"]["warnings"], 0)
        self.assertEqual(report["summary"]["total_images"], 3)
        self.assertEqual(report["summary"]["positive_images"], 2)
        self.assertEqual(report["summary"]["negative_images"], 1)
        self.assertEqual(report["summary"]["total_boxes"], 2)

    def test_missing_label_and_orphan_label(self) -> None:
        ds = _make_base_dataset(self.tmp)
        (ds / "labels/train/pos1.txt").unlink()
        (ds / "labels/val/ghost.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
        report = validate_dataset(ds)
        err_codes = {e["code"] for e in report["errors"]}
        self.assertIn("MISSING_LABEL_FILE", err_codes)
        self.assertIn("ORPHAN_LABEL_FILE", err_codes)

    def test_invalid_coordinates_and_class_id(self) -> None:
        ds = _make_base_dataset(self.tmp)
        (ds / "labels/train/pos1.txt").write_text(
            "0 1.2 0.5 0.2 0.2\n"       # center out of range
            "0 0.5 0.5 -0.1 0.2\n"      # non-positive width
            "0 0.95 0.5 0.3 0.2\n"      # box exceeds right frame
            "2 0.5 0.5 0.2 0.2\n"       # unknown class id
            "0 0.5 0.5 0.2\n",          # wrong token count
            encoding="utf-8",
        )
        report = validate_dataset(ds)
        err_codes = {e["code"] for e in report["errors"]}
        self.assertIn("CENTER_OUT_OF_RANGE", err_codes)
        self.assertIn("NON_POSITIVE_DIM", err_codes)
        self.assertIn("BOX_EXCEEDS_FRAME", err_codes)
        self.assertIn("UNKNOWN_CLASS_ID", err_codes)
        self.assertIn("INVALID_TOKEN_COUNT", err_codes)

    def test_corrupt_image_detected(self) -> None:
        ds = _make_base_dataset(self.tmp)
        (ds / "images/val/corrupt.jpg").write_bytes(b"not a real jpeg image")
        (ds / "labels/val/corrupt.txt").write_text("", encoding="utf-8")
        report = validate_dataset(ds)
        err_codes = {e["code"] for e in report["errors"]}
        self.assertIn("CORRUPT_IMAGE", err_codes)
        self.assertEqual(report["summary"]["corrupt_images"], 1)

    def test_tiny_duplicate_and_near_duplicate_boxes(self) -> None:
        ds = _make_base_dataset(self.tmp)
        (ds / "labels/train/pos1.txt").write_text(
            "0 0.500000 0.500000 0.300000 0.400000\n"
            "0 0.500000 0.500000 0.300000 0.400000\n"  # exact duplicate
            "0 0.502000 0.502000 0.300000 0.400000\n"  # near-duplicate high IoU
            "0 0.100000 0.100000 0.020000 0.020000\n", # 6x6 px on 300x300 image -> tiny
            encoding="utf-8",
        )
        report = validate_dataset(ds, ValidationConfig(min_box_px=16, dup_iou_threshold=0.90))
        warn_codes = {w["code"] for w in report["warnings"]}
        self.assertIn("DUPLICATE_BOX", warn_codes)
        self.assertIn("NEAR_DUPLICATE_BOX", warn_codes)
        self.assertIn("TINY_BOX_PX", warn_codes)

    def test_train_val_leakage_detected(self) -> None:
        ds = _make_base_dataset(self.tmp)
        shutil.copy2(ds / "images/train/pos1.jpg", ds / "images/val/leaked.jpg")
        (ds / "labels/val/leaked.txt").write_text("0 0.5 0.5 0.3 0.4\n", encoding="utf-8")
        report = validate_dataset(ds)
        err_codes = {e["code"] for e in report["errors"]}
        self.assertIn("TRAIN_VAL_LEAKAGE", err_codes)

    def test_exif_orientation_warning(self) -> None:
        ds = _make_base_dataset(self.tmp)
        _make_img(ds / "images/train/rotated.jpg", size=(300, 300), seed=404, exif_orientation=6)
        (ds / "labels/train/rotated.txt").write_text("", encoding="utf-8")
        report = validate_dataset(ds)
        warn_codes = {w["code"] for w in report["warnings"]}
        self.assertIn("EXIF_ORIENTATION", warn_codes)


if __name__ == "__main__":
    unittest.main()
