# Labeling Guideline: Hazardous Gas Cylinder Detection (`gas_cylinder`)

**Version:** 1.1 *(updated after QA Round 1–2 edge-case audit)*  
**Task:** 2D Object Detection (YOLO format) — Waste Bunker Hazard Screening Prototype  
**Target Class:** `0: gas_cylinder`

---

## 1. Objective & Safety Context

Wasteer's vision models screen incoming waste bunker deliveries to flag pressurized gas cylinders **before** they enter the incinerator, where thermal expansion causes explosions and plant downtime. Because missed cylinders (**false negatives**) carry severe safety risk, labeling must be **consistent, inclusive of damaged/weathered cylinders, and strictly separated from visually similar non-pressurized scrap**.

---

## 2. Class Definition (`0: gas_cylinder`)

### Include (Label as `0`)
Any sealed or formerly pressurized metallic vessel designed to store compressed or liquefied gas:
- **Domestic LPG / propane / butane tanks** (standard household, forklift, and BBQ cylinders, painted or rusted).
- **Industrial high-pressure gas bottles** (oxygen, acetylene, argon, nitrogen, CO₂, helium, welding gas cylinders — upright, lying flat, stacked, or in cages).
- **Small portable gas canisters / cartridges** (camping stove butane/propane canisters, blowtorch canisters, disposable refrigerant/helium cylinders).
- **Damaged, dented, rusted, or valve-missing cylinders** that retain a recognizable pressurized cylinder body (domed shoulder, welded foot-ring, or neck collar).

### Exclude (Do NOT Label)
- **Fire extinguishers**: Excluded from this prototype class to keep class semantics razor-sharp; tracked as a separate hazardous class in multi-class production models (`fire_extinguisher`).
- **Small consumer aerosol spray cans** (deodorant, spray paint, WD-40): Excluded due to distinct hazard profile and small scale.
- **Non-pressurized cylindrical lookalikes (Hard Negatives)**: Open-top steel drums/barrels (200L oil drums), hollow metal pipes/tubes, buckets, plastic jerrycans, water bottles, mufflers/exhaust pipes, and corrugated ductwork.
- **Fixed building infrastructure**: Stationary industrial storage silos or permanently plumbed overhead pipelines.

---

## 3. Bounding Box Drawing Rules (Standard Modal 2D Boxes)

1. **Modal Tight Axis-Aligned Fit**: Draw the smallest rectangle tightly enclosing **all visible pixels** of the cylinder (`min_x`, `min_y`, `max_x`, `max_y` of visible pixels, ≤ 2–3 px margin). Do **not** extrapolate/hallucinate hidden parts behind occluders or outside the image frame (standard COCO / Open Images / YOLO modal convention).
2. **Overlap with Foreground Objects Is Expected**: When a back cylinder's visible pixels wrap around a foreground cylinder or are split by a cage bar, draw **one single box** spanning all visible pixels—**even if part of that rectangle overlaps the foreground object**. Never shrink a box to "avoid" overlapping a front object (which cuts off visible shoulders/caps and distorts aspect ratios), and never split one cylinder into two boxes.
3. **Valves & Collars vs. Detachable Accessories**: Always **include** the integral cylinder valve, neck ring, protective shroud/collar, and welded foot-ring (critical cues separating pressurized tanks from scrap pipes). **Exclude** detachable external pressure regulators, gauge manifolds, and hoses protruding off the side.
4. **Orientations**: Cylinders lying horizontally, tilted, or upside-down receive a tight axis-aligned box enclosing their full visible diagonal extent.

---

## 4. Edge-Case Decision Rules

| Scenario | Rule |
| :--- | :--- |
| **Partial Occlusion (Front/Back)** | Label if **≥ 25%** of the cylinder is visible **and** a human can confidently recognize it as a pressurized gas cylinder (visible domed shoulder, collar, valve, or tank seam). Bound all visible pixels (box overlap with the occluding front bottle is expected). |
| **Deep Back Rows & Cap-Only Peeks** | **Skip** heavily occluded back-row cylinders where `< 25%` is visible (e.g., valve-cap-only peeks with no body/shoulder) or where the visible box would sit almost entirely inside a front cylinder's box (which causes YOLO NMS suppression & noisy gradients). |
| **Frame Truncation** | Same rule as occlusion: label if ≥ 25% visible and unambiguously identifiable via cylinder geometry; snap the box cleanly to the image edge (`0.0` or `1.0`). Skip valve-less edge slivers that could be another cylindrical object. |
| **Stacks / Cages / Clusters** | Label **every individually separable qualifying cylinder** with its own box. Never draw one coarse group box around an entire rack or pile. When a thin bar or chain crosses a cylinder, draw one box spanning both visible halves. |
| **Distant / Tiny Objects** | Skip cylinders smaller than **16 × 16 pixels** (or too blurry/low-contrast to confirm as a pressurized cylinder rather than a pipe or post). |
| **Negative Control Images** | Images containing zero valid cylinders **must** have an **empty `.txt` file** (0 bytes) with the matching image stem. Never omit the `.txt` file—this explicitly separates a *verified negative* from an *unlabeled image*. |

---

## 5. Visual Reference: DO vs. DON'T Examples

### A. Integral Valve IN vs. Detachable Pressure Regulators OUT
![Valve IN vs External Gauges OUT](assets/guide_01_valve_vs_regulator.jpg)

### B. Modal Overlap (Expected) & Skipping `< 25%` Back-Row Cap Peeks
![Modal Overlap vs Sliver and Tiny Back-Row Caps](assets/guide_02_overlap_and_backrow.jpg)

### C. Stacks & Piles: Individual Boxes vs. Coarse Group Boxing
![Individual Stack Boxes vs Coarse Group Box](assets/guide_03_stacks_individual_vs_group.jpg)

### D. Hard Negatives: Non-Pressurized Cylindrical Lookalikes (`0` Boxes)
![Hard Negative Paint Cans with Hazard Diamonds](assets/guide_04_hard_negative_lookalike.jpg)

---

## 6. Annotation Format & Quality Checklist

- **Format**: Standard YOLO text file (`<image_stem>.txt`), one object per line: `<class_id> <x_center> <y_center> <width> <height>` normalized to `[0.0, 1.0]`, UTF-8 encoded.
- **Pre-Submission Gate**: Every dataset change must pass `python3 validate_dataset.py --dataset dataset` with zero errors (valid pairing, positive/in-bounds boxes, no corrupt images, no duplicate boxes, and no train/val image leakage).
