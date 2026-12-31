# Wasteer Case Study: Hazardous Gas Cylinder Dataset Curation & Quality Check

A curated YOLO object detection prototype dataset, visual labeling specification, local browser-based YOLO annotation tool, standalone Python validation suite, and engineering presentation for detecting pressurized gas cylinders (`0: gas_cylinder`) in mixed industrial and waste environments.

---

## Repository Structure

```text
wasteer_case_study/
├── README.md                          # Project overview & quickstart
├── requirements.txt                   # Minimal Python dependencies (Pillow, PyYAML, NumPy)
├── validate_dataset.py                # Standalone CLI dataset validation & summary script
├── dataset/
│   ├── dataset.yaml                   # Standard Ultralytics YOLO configuration (nc: 1)
│   ├── sources.csv                    # Wikimedia Commons provenance, licenses & tags
│   ├── images/
│   │   ├── train/                     # 23 EXIF-normalized images (18 pos, 5 hard neg)
│   │   └── val/                       # 7 EXIF-normalized images (5 pos, 2 hard neg)
│   └── labels/
│       ├── train/                     # 23 YOLO .txt files (5 empty = verified negatives)
│       └── val/                       # 7 YOLO .txt files (2 empty = verified negatives)
├── docs/
│   ├── labeling_guideline.md          # Labeling specification (v1.1) with DO/DON'T examples
│   ├── labeling_guideline.pdf         # Print-ready PDF (1-page spec + visual reference)
│   └── assets/                        # Embedded DO/DON'T example images
├── scripts/
│   └── annotate_tool.py               # Zero-dependency local browser YOLO annotator
├── tests/
│   └── test_validate_dataset.py       # 7 unit tests verifying validator error/warning rules
└── presentation/
    └── slides.pdf                     # 8-slide widescreen engineering presentation
```

---

## Dataset Snapshot

| Split | Images | Positive | Hard Negative | Neg % | Bounding Boxes | Avg Boxes / Pos |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Train** | 23 (76.7%) | 18 | 5 | 21.7% | 97 | 5.39 |
| **Val** | 7 (23.3%) | 5 | 2 | 28.6% | 41 | 8.20 |
| **Total** | **30** | **23** | **7** | **23.3%** | **138** | **6.00** |

- **Class**: `0: gas_cylinder` (domestic LPG/propane tanks, industrial oxygen/acetylene/welding bottles, portable camping canisters, weathered/corroded tanks, wide-angle distant trucks).
- **Scale Diversity**: Native resolution = `14 small / 20 medium / 104 large`; at YOLO `imgsz=640` = **`22 small (15.9%) / 57 medium (41.3%) / 59 large (42.8%)`** (normalized area `0.053%` to `84.6%`, median `2.02%`).
- **Safe Non-Pressurized Hard Negatives (7 images)**: Cylindrical metal paint cans with flammable hazard diamonds (`neg_04`), rusted horizontal 200L steel barrel stack (`neg_05`), scattered oil drums (`neg_val_01`), rusted scrap metal pipes (`neg_01`), plastic jerrycans/debris (`neg_03`), scrap metal heap (`neg_02`), and a bunker-like combustible waste heap (`neg_val_02`)—all saved with explicit 0-byte `.txt` files. Fire extinguishers are intentionally omitted from negatives in this single-class prototype to avoid negative-gradient conflict on red pressurized cylinders.
- **Licensing**: 100% Creative Commons / Public Domain sourced from Wikimedia Commons with full attribution & URLs in [dataset/sources.csv](dataset/sources.csv).

---

## Quickstart

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run Automated Dataset Validation
```bash
python3 validate_dataset.py --dataset dataset
```
Optional CI flags:
```bash
# Export JSON audit report and fail on warnings as well as errors
python3 validate_dataset.py --dataset dataset --json-report report.json --strict

# Tune geometry thresholds via CLI flags
python3 validate_dataset.py --dataset dataset --min-box-px 16 --max-aspect-ratio 12.0 --dup-iou 0.90
```

### 3. Run Unit Tests (Synthetic Broken Dataset Fixtures)
```bash
python3 -m unittest discover -s tests -v
```

### 4. Inspect or Edit Annotations Locally
```bash
python3 scripts/annotate_tool.py --dataset dataset --port 8765
```

---

## Key Deliverables

1. **Dataset & Config**: `dataset/` with standard YOLO train/val layout, `dataset/dataset.yaml`, and `dataset/sources.csv`.
2. **Labeling Guideline (v1.1)**: `docs/labeling_guideline.md` and `docs/labeling_guideline.pdf`.
3. **Automated Validator & Tests**: `validate_dataset.py`, `requirements.txt`, and `tests/test_validate_dataset.py`.
4. **Presentation**: `presentation/slides.pdf` (8-slide engineering walkthrough).
