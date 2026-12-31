#!/usr/bin/env python3
"""Standalone YOLO Dataset Validation & Quality Audit Script.

Validates a YOLO object detection dataset for structural integrity, file pairing,
image health, train/val leakage, annotation geometry, and common quality issues,
then prints a concise summary report (and optional JSON export for CI pipelines).

Usage:
    python3 validate_dataset.py --dataset dataset
    python3 validate_dataset.py --dataset dataset --json-report report.json --strict
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import yaml
from PIL import ExifTags, Image, UnidentifiedImageError

SUPPORTED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
ORIENTATION_TAG = next((k for k, v in ExifTags.TAGS.items() if v == "Orientation"), 274)


@dataclass
class ValidationConfig:
    min_box_px: int = 16
    min_box_area: float = 0.0005
    max_box_area: float = 0.95
    max_aspect_ratio: float = 10.0
    dup_iou_threshold: float = 0.90
    coord_epsilon: float = 1e-5
    near_dup_hamming: int = 4


@dataclass
class Issue:
    severity: str  # "ERROR" or "WARNING"
    code: str
    message: str
    path: str = ""
    line: Optional[int] = None


@dataclass
class BoxRecord:
    class_id: int
    xc: float
    yc: float
    w: float
    h: float
    px_w: float
    px_h: float
    area_norm: float
    line_num: int
    px_w_640: float = 0.0
    px_h_640: float = 0.0


@dataclass
class ImageRecord:
    split: str
    image_path: Path
    label_path: Path
    width: int = 0
    height: int = 0
    corrupt: bool = False
    sha256: str = ""
    dhash: Optional[int] = None
    has_label_file: bool = False
    boxes: List[BoxRecord] = field(default_factory=list)

    @property
    def is_positive(self) -> bool:
        return self.has_label_file and len(self.boxes) > 0

    @property
    def is_negative(self) -> bool:
        return self.has_label_file and len(self.boxes) == 0


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_dhash(img: Image.Image, hash_size: int = 8) -> int:
    """Compute a 64-bit difference hash (dHash) for near-duplicate detection."""
    gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    pixels = np.asarray(gray, dtype=np.int16)
    diff = pixels[:, 1:] > pixels[:, :-1]
    bits = 0
    for val in diff.flatten():
        bits = (bits << 1) | int(val)
    return bits


def hamming_distance(h1: int, h2: int) -> int:
    return bin(h1 ^ h2).count("1")


def compute_iou(b1: BoxRecord, b2: BoxRecord) -> float:
    x1_a, y1_a = b1.xc - b1.w / 2.0, b1.yc - b1.h / 2.0
    x2_a, y2_a = b1.xc + b1.w / 2.0, b1.yc + b1.h / 2.0
    x1_b, y1_b = b2.xc - b2.w / 2.0, b2.yc - b2.h / 2.0
    x2_b, y2_b = b2.xc + b2.w / 2.0, b2.yc + b2.h / 2.0

    inter_x1 = max(x1_a, x1_b)
    inter_y1 = max(y1_a, y1_b)
    inter_x2 = min(x2_a, x2_b)
    inter_y2 = min(y2_a, y2_b)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0.0:
        return 0.0
    union_area = (b1.w * b1.h) + (b2.w * b2.h) - inter_area
    return inter_area / union_area if union_area > 0.0 else 0.0


def load_dataset_config(dataset_dir: Path, issues: List[Issue]) -> Tuple[Dict[str, Path], Dict[int, str]]:
    yaml_path = dataset_dir / "dataset.yaml"
    splits: Dict[str, Path] = {}
    class_names: Dict[int, str] = {}

    if not yaml_path.exists():
        issues.append(Issue("ERROR", "MISSING_CONFIG", "dataset.yaml not found in dataset directory.", str(yaml_path)))
        # Fall back to standard images/train and images/val paths so checks can still run
        for split in ("train", "val"):
            splits[split] = dataset_dir / "images" / split
        return splits, {0: "class_0"}

    try:
        cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    except Exception as exc:
        issues.append(Issue("ERROR", "INVALID_YAML", f"Failed to parse dataset.yaml: {exc}", str(yaml_path)))
        return splits, class_names

    raw_base = cfg.get("path", ".")
    base_dir = (dataset_dir / raw_base).resolve() if not Path(raw_base).is_absolute() else Path(raw_base)

    for split in ("train", "val"):
        rel = cfg.get(split)
        if not rel:
            issues.append(Issue("ERROR", "MISSING_SPLIT_KEY", f"Missing '{split}' entry in dataset.yaml.", str(yaml_path)))
            continue
        split_img_dir = (base_dir / rel).resolve()
        if not split_img_dir.exists():
            issues.append(Issue("ERROR", "MISSING_SPLIT_DIR", f"Split image directory does not exist: {split_img_dir}", str(split_img_dir)))
        splits[split] = split_img_dir

    names_raw = cfg.get("names")
    if isinstance(names_raw, dict):
        for k, v in names_raw.items():
            try:
                class_names[int(k)] = str(v)
            except (TypeError, ValueError):
                issues.append(Issue("ERROR", "INVALID_CLASS_ID", f"Non-integer class key '{k}' in dataset.yaml.", str(yaml_path)))
    elif isinstance(names_raw, list):
        class_names = {i: str(name) for i, name in enumerate(names_raw)}
    else:
        issues.append(Issue("ERROR", "MISSING_NAMES", "Missing or invalid 'names' mapping in dataset.yaml.", str(yaml_path)))

    nc = cfg.get("nc")
    if nc is not None and class_names and int(nc) != len(class_names):
        issues.append(
            Issue(
                "ERROR",
                "NC_MISMATCH",
                f"dataset.yaml 'nc' ({nc}) does not match number of 'names' entries ({len(class_names)}).",
                str(yaml_path),
            )
        )

    return splits, class_names


def infer_label_dir(img_dir: Path) -> Path:
    parts = list(img_dir.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == "images":
            parts[i] = "labels"
            return Path(*parts)
    return img_dir.parent.parent / "labels" / img_dir.name


def inspect_image(rec: ImageRecord, issues: List[Issue], dataset_dir: Path) -> None:
    rel = str(rec.image_path.relative_to(dataset_dir)) if dataset_dir in rec.image_path.parents else str(rec.image_path)
    try:
        rec.sha256 = compute_sha256(rec.image_path)
    except OSError as exc:
        rec.corrupt = True
        issues.append(Issue("ERROR", "UNREADABLE_IMAGE", f"Cannot read image bytes: {exc}", rel))
        return

    try:
        with Image.open(rec.image_path) as im:
            im.verify()
        with Image.open(rec.image_path) as im:
            im.load()
            rec.width, rec.height = im.size
            if rec.width <= 0 or rec.height <= 0:
                rec.corrupt = True
                issues.append(Issue("ERROR", "ZERO_DIM_IMAGE", f"Image has invalid dimensions {rec.width}x{rec.height}.", rel))
                return
            exif = im.getexif()
            orientation = exif.get(ORIENTATION_TAG, 1) if exif else 1
            if orientation not in (1, None):
                issues.append(
                    Issue(
                        "WARNING",
                        "EXIF_ORIENTATION",
                        f"Non-default EXIF Orientation={orientation} detected; may cause coordinate rotation mismatch across tools.",
                        rel,
                    )
                )
            rec.dhash = compute_dhash(im)
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        rec.corrupt = True
        issues.append(Issue("ERROR", "CORRUPT_IMAGE", f"Corrupt or unreadable image file: {exc}", rel))


def validate_label_file(
    rec: ImageRecord,
    valid_class_ids: set[int],
    cfg: ValidationConfig,
    issues: List[Issue],
    dataset_dir: Path,
) -> None:
    rel_lbl = str(rec.label_path.relative_to(dataset_dir)) if dataset_dir in rec.label_path.parents else str(rec.label_path)
    if not rec.label_path.exists():
        rec.has_label_file = False
        issues.append(
            Issue(
                "ERROR",
                "MISSING_LABEL_FILE",
                f"No matching label file found for image '{rec.image_path.name}' (use an empty .txt for verified negatives).",
                rel_lbl,
            )
        )
        return

    rec.has_label_file = True
    try:
        raw_lines = rec.label_path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as exc:
        issues.append(Issue("ERROR", "UNREADABLE_LABEL", f"Failed to read UTF-8 label file: {exc}", rel_lbl))
        return

    parsed_boxes: List[BoxRecord] = []
    seen_exact: Dict[Tuple[int, float, float, float, float], int] = {}

    for line_num, raw in enumerate(raw_lines, start=1):
        stripped = raw.strip()
        if not stripped:
            if len(raw_lines) > 1:
                issues.append(Issue("WARNING", "BLANK_LINE_IN_LABEL", "Blank line inside non-empty label file.", rel_lbl, line_num))
            continue

        tokens = stripped.split()
        if len(tokens) != 5:
            issues.append(
                Issue(
                    "ERROR",
                    "INVALID_TOKEN_COUNT",
                    f"Expected 5 columns (<class> <xc> <yc> <w> <h>), got {len(tokens)}: '{stripped}'.",
                    rel_lbl,
                    line_num,
                )
            )
            continue

        try:
            cls_id = int(tokens[0])
            if str(cls_id) != tokens[0] and not tokens[0].isdigit():
                raise ValueError("non-integer class id")
        except ValueError:
            issues.append(Issue("ERROR", "INVALID_CLASS_ID", f"Class ID '{tokens[0]}' is not an integer.", rel_lbl, line_num))
            continue

        if valid_class_ids and cls_id not in valid_class_ids:
            issues.append(
                Issue(
                    "ERROR",
                    "UNKNOWN_CLASS_ID",
                    f"Class ID {cls_id} is not defined in dataset.yaml (valid: {sorted(valid_class_ids)}).",
                    rel_lbl,
                    line_num,
                )
            )
            continue

        try:
            xc, yc, w, h = (float(t) for t in tokens[1:])
        except ValueError:
            issues.append(Issue("ERROR", "NON_NUMERIC_COORD", f"Non-numeric coordinate in '{stripped}'.", rel_lbl, line_num))
            continue

        if not all(math.isfinite(v) for v in (xc, yc, w, h)):
            issues.append(Issue("ERROR", "NON_FINITE_COORD", f"NaN or Inf coordinate detected in '{stripped}'.", rel_lbl, line_num))
            continue

        # Validate coordinate bounds & positive dimensions
        coord_error = False
        if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0):
            issues.append(
                Issue(
                    "ERROR",
                    "CENTER_OUT_OF_RANGE",
                    f"Box center ({xc:.6f}, {yc:.6f}) outside normalized [0.0, 1.0] range.",
                    rel_lbl,
                    line_num,
                )
            )
            coord_error = True

        if w <= 0.0 or h <= 0.0:
            issues.append(
                Issue(
                    "ERROR",
                    "NON_POSITIVE_DIM",
                    f"Box width/height must be strictly positive, got w={w:.6f}, h={h:.6f}.",
                    rel_lbl,
                    line_num,
                )
            )
            coord_error = True
        elif w > 1.0 or h > 1.0:
            issues.append(
                Issue(
                    "ERROR",
                    "DIM_OUT_OF_RANGE",
                    f"Box width/height exceeds 1.0: w={w:.6f}, h={h:.6f}.",
                    rel_lbl,
                    line_num,
                )
            )
            coord_error = True

        if not coord_error:
            x1, y1 = xc - w / 2.0, yc - h / 2.0
            x2, y2 = xc + w / 2.0, yc + h / 2.0
            eps = cfg.coord_epsilon
            if x1 < -eps or y1 < -eps or x2 > 1.0 + eps or y2 > 1.0 + eps:
                issues.append(
                    Issue(
                        "ERROR",
                        "BOX_EXCEEDS_FRAME",
                        f"Box edges ({x1:.5f}, {y1:.5f}, {x2:.5f}, {y2:.5f}) extend outside [0.0, 1.0].",
                        rel_lbl,
                        line_num,
                    )
                )
                coord_error = True

        if coord_error:
            continue

        px_w = w * rec.width if rec.width > 0 else 0.0
        px_h = h * rec.height if rec.height > 0 else 0.0
        scale640 = 640.0 / max(rec.width, rec.height) if max(rec.width, rec.height) > 0 else 0.0
        area_norm = w * h
        box = BoxRecord(
            cls_id, xc, yc, w, h, px_w, px_h, area_norm, line_num,
            px_w_640=px_w * scale640,
            px_h_640=px_h * scale640,
        )

        # Duplicate exact coordinate check
        sig = (cls_id, round(xc, 6), round(yc, 6), round(w, 6), round(h, 6))
        if sig in seen_exact:
            issues.append(
                Issue(
                    "WARNING",
                    "DUPLICATE_BOX",
                    f"Exact duplicate box of line {seen_exact[sig]}: class={cls_id} ({xc:.4f}, {yc:.4f}, {w:.4f}, {h:.4f}).",
                    rel_lbl,
                    line_num,
                )
            )
        else:
            seen_exact[sig] = line_num

        # Tiny box check (pixel dimensions and normalized area)
        if rec.width > 0 and (px_w < cfg.min_box_px or px_h < cfg.min_box_px):
            issues.append(
                Issue(
                    "WARNING",
                    "TINY_BOX_PX",
                    f"Extremely tiny box ({px_w:.1f}x{px_h:.1f} px < {cfg.min_box_px}px threshold).",
                    rel_lbl,
                    line_num,
                )
            )
        elif area_norm < cfg.min_box_area:
            issues.append(
                Issue(
                    "WARNING",
                    "TINY_BOX_AREA",
                    f"Extremely tiny normalized box area ({area_norm:.6f} < {cfg.min_box_area}).",
                    rel_lbl,
                    line_num,
                )
            )

        # Oversized box check
        if area_norm > cfg.max_box_area:
            issues.append(
                Issue(
                    "WARNING",
                    "OVERSIZED_BOX",
                    f"Box covers {area_norm * 100:.1f}% of image (> {cfg.max_box_area * 100:.0f}% threshold).",
                    rel_lbl,
                    line_num,
                )
            )

        # Extreme aspect ratio check
        if rec.width > 0 and px_w > 0 and px_h > 0:
            ar = max(px_w / px_h, px_h / px_w)
            if ar > cfg.max_aspect_ratio:
                issues.append(
                    Issue(
                        "WARNING",
                        "EXTREME_ASPECT_RATIO",
                        f"Extreme bounding box aspect ratio {ar:.1f}:1 (> {cfg.max_aspect_ratio}:1).",
                        rel_lbl,
                        line_num,
                    )
                )

        parsed_boxes.append(box)

    # Near-duplicate high-IoU boxes (same class)
    for i in range(len(parsed_boxes)):
        for j in range(i + 1, len(parsed_boxes)):
            b1, b2 = parsed_boxes[i], parsed_boxes[j]
            if b1.class_id != b2.class_id:
                continue
            # Skip already-reported exact duplicates
            if (
                round(b1.xc, 6) == round(b2.xc, 6)
                and round(b1.yc, 6) == round(b2.yc, 6)
                and round(b1.w, 6) == round(b2.w, 6)
                and round(b1.h, 6) == round(b2.h, 6)
            ):
                continue
            iou = compute_iou(b1, b2)
            if iou >= cfg.dup_iou_threshold:
                issues.append(
                    Issue(
                        "WARNING",
                        "NEAR_DUPLICATE_BOX",
                        f"High overlap (IoU={iou:.3f}) between boxes on lines {b1.line_num} and {b2.line_num}.",
                        rel_lbl,
                        b2.line_num,
                    )
                )

    rec.boxes = parsed_boxes


def check_image_duplicates(records: Sequence[ImageRecord], cfg: ValidationConfig, issues: List[Issue], dataset_dir: Path) -> None:
    by_sha: Dict[str, List[ImageRecord]] = defaultdict(list)
    for rec in records:
        if not rec.corrupt and rec.sha256:
            by_sha[rec.sha256].append(rec)

    exact_pairs: set[Tuple[Path, Path]] = set()
    for group in by_sha.values():
        if len(group) > 1:
            splits_seen = {r.split for r in group}
            names = [f"{r.split}/{r.image_path.name}" for r in group]
            if len(splits_seen) > 1:
                issues.append(
                    Issue(
                        "ERROR",
                        "TRAIN_VAL_LEAKAGE",
                        f"Identical image duplicated across train/val splits: {', '.join(names)}.",
                        names[0],
                    )
                )
            else:
                issues.append(
                    Issue(
                        "WARNING",
                        "DUPLICATE_IMAGE",
                        f"Identical duplicate images within '{group[0].split}' split: {', '.join(names)}.",
                        names[0],
                    )
                )
            for i in range(len(group)):
                for j in range(i + 1, len(group)):
                    exact_pairs.add((group[i].image_path, group[j].image_path))
                    exact_pairs.add((group[j].image_path, group[i].image_path))

    # Perceptual near-duplicate check (dHash)
    valid = [r for r in records if not r.corrupt and r.dhash is not None]
    for i in range(len(valid)):
        for j in range(i + 1, len(valid)):
            r1, r2 = valid[i], valid[j]
            if (r1.image_path, r2.image_path) in exact_pairs:
                continue
            dist = hamming_distance(r1.dhash, r2.dhash)  # type: ignore[arg-type]
            if dist <= cfg.near_dup_hamming:
                n1 = f"{r1.split}/{r1.image_path.name}"
                n2 = f"{r2.split}/{r2.image_path.name}"
                if r1.split != r2.split:
                    issues.append(
                        Issue(
                            "ERROR",
                            "NEAR_DUP_LEAKAGE",
                            f"Near-duplicate images across splits (dHash distance={dist}): {n1} <-> {n2}.",
                            n1,
                        )
                    )
                else:
                    issues.append(
                        Issue(
                            "WARNING",
                            "NEAR_DUP_IMAGE",
                            f"Near-duplicate images in '{r1.split}' (dHash distance={dist}): {n1} <-> {n2}.",
                            n1,
                        )
                    )


def validate_dataset(dataset_dir: Path, cfg: Optional[ValidationConfig] = None) -> Dict[str, Any]:
    cfg = cfg or ValidationConfig()
    dataset_dir = dataset_dir.resolve()
    issues: List[Issue] = []
    records: List[ImageRecord] = []

    splits, class_names = load_dataset_config(dataset_dir, issues)
    valid_class_ids = set(class_names.keys())

    for split, img_dir in splits.items():
        if not img_dir.exists():
            continue
        lbl_dir = infer_label_dir(img_dir)
        if not lbl_dir.exists():
            issues.append(Issue("ERROR", "MISSING_LABEL_DIR", f"Label directory does not exist: {lbl_dir}", str(lbl_dir)))

        img_files = sorted(p for p in img_dir.iterdir() if p.is_file() and not p.name.startswith("."))
        lbl_files = sorted(p for p in lbl_dir.iterdir() if p.is_file() and not p.name.startswith(".")) if lbl_dir.exists() else []

        stem_to_imgs: Dict[str, List[Path]] = defaultdict(list)
        valid_imgs: List[Path] = []
        for p in img_files:
            if p.suffix.lower() not in SUPPORTED_IMAGE_EXTS:
                issues.append(Issue("WARNING", "UNSUPPORTED_FILE", f"Unexpected non-image file in images/{split}: {p.name}", str(p)))
                continue
            stem_to_imgs[p.stem].append(p)
            valid_imgs.append(p)

        for stem, paths in stem_to_imgs.items():
            if len(paths) > 1:
                issues.append(
                    Issue(
                        "ERROR",
                        "DUPLICATE_IMAGE_STEM",
                        f"Multiple images share stem '{stem}' in {split}: {[p.name for p in paths]}.",
                        f"images/{split}/{paths[0].name}",
                    )
                )

        # Orphan label check
        valid_stems = set(stem_to_imgs.keys())
        for lp in lbl_files:
            if lp.suffix.lower() != ".txt":
                issues.append(Issue("WARNING", "UNEXPECTED_LABEL_FILE", f"Non-.txt file in labels/{split}: {lp.name}", str(lp)))
                continue
            if lp.stem not in valid_stems:
                rel_lp = str(lp.relative_to(dataset_dir)) if dataset_dir in lp.parents else str(lp)
                issues.append(Issue("ERROR", "ORPHAN_LABEL_FILE", f"Label file '{lp.name}' has no corresponding image.", rel_lp))

        for img_path in valid_imgs:
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            rec = ImageRecord(split=split, image_path=img_path, label_path=lbl_path)
            inspect_image(rec, issues, dataset_dir)
            validate_label_file(rec, valid_class_ids, cfg, issues, dataset_dir)
            records.append(rec)

    check_image_duplicates(records, cfg, issues, dataset_dir)

    # Aggregate statistics
    split_stats: Dict[str, Dict[str, Any]] = {}
    class_counts: Counter[int] = Counter()
    all_boxes: List[BoxRecord] = []

    for split in ("train", "val"):
        s_recs = [r for r in records if r.split == split]
        s_pos = [r for r in s_recs if r.is_positive]
        s_neg = [r for r in s_recs if r.is_negative]
        s_unlbl = [r for r in s_recs if not r.has_label_file]
        s_boxes = [b for r in s_recs for b in r.boxes]
        all_boxes.extend(s_boxes)
        for b in s_boxes:
            class_counts[b.class_id] += 1
        split_stats[split] = {
            "images": len(s_recs),
            "positive_images": len(s_pos),
            "negative_images": len(s_neg),
            "unlabeled_images": len(s_unlbl),
            "corrupt_images": sum(1 for r in s_recs if r.corrupt),
            "boxes": len(s_boxes),
            "avg_boxes_per_positive": round(len(s_boxes) / len(s_pos), 2) if s_pos else 0.0,
            "negative_ratio": round(len(s_neg) / len(s_recs), 3) if s_recs else 0.0,
        }

    total_imgs = len(records)
    total_pos = sum(1 for r in records if r.is_positive)
    total_neg = sum(1 for r in records if r.is_negative)
    total_boxes = len(all_boxes)

    # Box scale distribution (COCO pixel-area buckets: small < 32^2, medium < 96^2, large >= 96^2)
    scale_buckets = {"small (<32² px)": 0, "medium (32²–96² px)": 0, "large (>=96² px)": 0}
    scale_buckets_640 = {"small (<32² px)": 0, "medium (32²–96² px)": 0, "large (>=96² px)": 0}
    for b in all_boxes:
        for area, buckets in ((b.px_w * b.px_h, scale_buckets), (b.px_w_640 * b.px_h_640, scale_buckets_640)):
            if area < 32 * 32:
                buckets["small (<32² px)"] += 1
            elif area < 96 * 96:
                buckets["medium (32²–96² px)"] += 1
            else:
                buckets["large (>=96² px)"] += 1

    norm_areas = [b.area_norm for b in all_boxes]
    box_stats = {
        "min_area_norm": round(min(norm_areas), 5) if norm_areas else 0.0,
        "median_area_norm": round(statistics.median(norm_areas), 5) if norm_areas else 0.0,
        "max_area_norm": round(max(norm_areas), 5) if norm_areas else 0.0,
        "scale_buckets": scale_buckets,
        "scale_buckets_640": scale_buckets_640,
    }

    errors = [i for i in issues if i.severity == "ERROR"]
    warnings = [i for i in issues if i.severity == "WARNING"]

    return {
        "dataset_dir": str(dataset_dir),
        "status": "FAIL" if errors else ("PASS_WITH_WARNINGS" if warnings else "PASS"),
        "summary": {
            "total_images": total_imgs,
            "total_boxes": total_boxes,
            "positive_images": total_pos,
            "negative_images": total_neg,
            "unlabeled_images": sum(1 for r in records if not r.has_label_file),
            "corrupt_images": sum(1 for r in records if r.corrupt),
            "negative_ratio": round(total_neg / total_imgs, 3) if total_imgs else 0.0,
            "train_val_ratio": (
                f"{round(split_stats['train']['images'] / total_imgs * 100, 1)}% / "
                f"{round(split_stats['val']['images'] / total_imgs * 100, 1)}%"
                if total_imgs
                else "0% / 0%"
            ),
            "avg_boxes_per_positive": round(total_boxes / total_pos, 2) if total_pos else 0.0,
        },
        "splits": split_stats,
        "classes": {class_names.get(cid, str(cid)): cnt for cid, cnt in sorted(class_counts.items())},
        "box_geometry": box_stats,
        "counts": {"errors": len(errors), "warnings": len(warnings)},
        "errors": [asdict(e) for e in errors],
        "warnings": [asdict(w) for w in warnings],
    }


def print_report(report: Dict[str, Any]) -> None:
    s = report["summary"]
    splits = report["splits"]
    errs = report["errors"]
    warns = report["warnings"]

    bar = "=" * 72
    print(bar)
    print("  WASTEER DATASET VALIDATION REPORT")
    print(bar)
    print(f"Dataset Path      : {report['dataset_dir']}")
    print(f"Validation Status : {report['status']}  ({len(errs)} errors, {len(warns)} warnings)")
    print("-" * 72)
    print("SUMMARY")
    print(f"  Total Images        : {s['total_images']}  (Train/Val: {s['train_val_ratio']})")
    print(f"  Positive Images     : {s['positive_images']}  ({(1 - s['negative_ratio']) * 100:.1f}%)")
    print(f"  Negative Images     : {s['negative_images']}  ({s['negative_ratio'] * 100:.1f}%)")
    print(f"  Total Bounding Boxes: {s['total_boxes']}  (avg {s['avg_boxes_per_positive']:.2f} / positive image)")
    print("-" * 72)
    print("SPLIT BREAKDOWN")
    print(f"  {'Split':<8} {'Images':>7} {'Pos':>6} {'Neg':>6} {'Neg%':>7} {'Boxes':>7} {'Boxes/Pos':>10}")
    for split in ("train", "val"):
        sp = splits[split]
        print(
            f"  {split:<8} {sp['images']:>7} {sp['positive_images']:>6} {sp['negative_images']:>6} "
            f"{sp['negative_ratio'] * 100:>6.1f}% {sp['boxes']:>7} {sp['avg_boxes_per_positive']:>10.2f}"
        )
    print("-" * 72)
    print("CLASS DISTRIBUTION & BOX SCALE")
    if report["classes"]:
        for name, cnt in report["classes"].items():
            print(f"  Class '{name}': {cnt} boxes")
    else:
        print("  (No valid bounding boxes found)")
    bg = report["box_geometry"]
    print(
        f"  Normalized Area     : min={bg['min_area_norm']:.5f}, "
        f"median={bg['median_area_norm']:.5f}, max={bg['max_area_norm']:.5f}"
    )
    buckets_str = ", ".join(f"{k}: {v}" for k, v in bg["scale_buckets"].items())
    buckets640_str = ", ".join(f"{k}: {v}" for k, v in bg["scale_buckets_640"].items())
    print(f"  Scale (Native px)   : {buckets_str}")
    print(f"  Scale (at 640px)    : {buckets640_str}")

    if errs:
        print("-" * 72)
        print(f"ERRORS ({len(errs)})")
        for e in errs:
            loc = f"{e['path']}:{e['line']}" if e["line"] else e["path"]
            print(f"  [ERROR] [{e['code']}] {loc} — {e['message']}")

    if warns:
        print("-" * 72)
        print(f"WARNINGS ({len(warns)})")
        for w in warns:
            loc = f"{w['path']}:{w['line']}" if w["line"] else w["path"]
            print(f"  [WARN ] [{w['code']}] {loc} — {w['message']}")

    print(bar)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Validate a YOLO object detection dataset.")
    parser.add_argument("--dataset", type=Path, default=Path("dataset"), help="Path to dataset directory containing dataset.yaml.")
    parser.add_argument("--min-box-px", type=int, default=16, help="Minimum box width/height in pixels before flagging as tiny.")
    parser.add_argument("--min-box-area", type=float, default=0.0005, help="Minimum normalized box area before flagging as tiny.")
    parser.add_argument("--max-box-area", type=float, default=0.95, help="Maximum normalized box area before flagging as oversized.")
    parser.add_argument("--max-aspect-ratio", type=float, default=10.0, help="Maximum pixel aspect ratio before flagging.")
    parser.add_argument("--dup-iou", type=float, default=0.90, help="IoU threshold for flagging near-duplicate same-class boxes.")
    parser.add_argument("--near-dup-hamming", type=int, default=4, help="Max dHash Hamming distance for near-duplicate image detection.")
    parser.add_argument("--json-report", type=Path, default=None, help="Optional path to save machine-readable JSON report.")
    parser.add_argument("--strict", action="store_true", help="Exit with code 1 on warnings as well as errors.")
    args = parser.parse_args(argv)

    cfg = ValidationConfig(
        min_box_px=args.min_box_px,
        min_box_area=args.min_box_area,
        max_box_area=args.max_box_area,
        max_aspect_ratio=args.max_aspect_ratio,
        dup_iou_threshold=args.dup_iou,
        near_dup_hamming=args.near_dup_hamming,
    )
    report = validate_dataset(args.dataset, cfg)
    print_report(report)

    if args.json_report:
        args.json_report.parent.mkdir(parents=True, exist_ok=True)
        args.json_report.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"JSON report written to: {args.json_report}")

    if report["counts"]["errors"] > 0:
        return 1
    if args.strict and report["counts"]["warnings"] > 0:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
