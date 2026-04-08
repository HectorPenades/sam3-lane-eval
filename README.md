# SAM3 Lane Detection Evaluator

Evaluates [SAM3](https://huggingface.co/facebook/sam3) zero-shot lane detection against CULane-style ground truth. Produces **Precision, Recall, F1, Image Accuracy, and Coverage** metrics at configurable IoU thresholds and GT line widths.

---

## Overview

The pipeline:

1. Loads a CULane dataset split (image list + `.lines.txt` label files)
2. Runs **SAM3** (`facebook/sam3`) with a text prompt to get instance masks per frame
3. Filters and **merges SAM3 mask fragments** into lane groups (PCA angle + collinearity) — handles dashed lanes detected as multiple small masks
4. **Deduplicates** merged masks by IoU to avoid inflated false positives
5. Renders GT lane polylines as binary masks at a configurable thickness (margin)
6. Evaluates with **Hungarian matching** on the IoU matrix
7. Aggregates **Precision / Recall / F1 / Image Accuracy / Coverage** per IoU threshold

```
Image → SAM3 → raw masks → filter (area, elongation)
      → grouping (angle + collinearity) → merge fragments
      → IoU deduplication → N predicted lane masks

GT .lines.txt → render at line_width_px → binary masks

Hungarian matching (pred vs GT) → TP / FP / FN per IoU threshold
→ P / R / F1 / ImageAccuracy

pred union ∩ GT band → CoverageRecall / CoveragePrecision / CoverageF1
```

Two evaluation metrics run simultaneously:
- **IoU-based** (standard CULane): Hungarian matching, lane-level TP/FP/FN
- **Coverage-based** (robust to dashed/discontinuous lanes): measures what fraction of the GT band is covered by predictions, regardless of line continuity or variable detection thickness

---

## Directory Structure

```
sam3_lane_eval/
├── run.py               # Entry point — CLI argument parsing
├── pipeline.py          # Orchestrator: image mode + video mode + cache
├── sam3_interface.py    # SAM3 model wrappers (image + video/tracking)
├── mask_processing.py   # Fragment merging + GT mask rendering
├── evaluation.py        # IoU, Hungarian matching, coverage metrics
├── dataset.py           # CULane dataset loader (.lines.txt parser)
├── config.py            # PipelineConfig dataclass + YAML loader
├── config.yaml          # Default configuration (edit this)
├── requirements.txt     # Python dependencies (pip)
├── environment.yml      # Conda environment
└── SAM3_LaneDetection/  # Legacy prototype (reference + ML classifier)
    ├── infer_visualize.py
    ├── train_ml_filter.py
    └── best_classifier_label30.pkl
```

---

## Installation

### Conda (recommended)

```bash
conda env create -f environment.yml
conda activate sam3-lane
```

### pip

```bash
pip install -r requirements.txt
```

**Key dependencies:** `torch`, `transformers>=4.51`, `opencv-python`, `scipy`, `numpy`, `tqdm`, `PyYAML`, `Pillow`, `accelerate`

> The first run downloads `facebook/sam3` (~2 GB) from HuggingFace automatically.

---

## Dataset Format (CULane-style)

```
<data_root>/
├── list/
│   ├── test.txt          # one relative image path per line
│   └── train.txt
├── driver_00_30frame/    # flat sequence (consecutive frames)
│   ├── 00000.jpg
│   ├── 00000.lines.txt
│   └── ...
└── driver_100_30frame/   # video clips
    └── 05250325_0272.MP4/
        ├── 00000.jpg
        ├── 00000.lines.txt
        └── ...
```

**`.lines.txt` format** — each line is one lane polyline:

```
x1 y1 x2 y2 x3 y3 ...
```

- Space-separated `x y` pairs
- Points ordered bottom-to-top
- Left/right lane assigned by x-centroid
- Empty file = no lanes in that frame

**`test.txt` / `train.txt`:**

```
/driver_00_30frame/00000.jpg
/driver_00_30frame/00001.jpg
...
```

---

## Configuration

Edit **`config.yaml`** — this is the main config file. CLI flags override it when provided.

```yaml
# --- Model ---
text_prompt: "lane line marking"   # Text prompt sent to SAM3
score_threshold: 0.5               # Min SAM3 confidence to keep a mask
mask_threshold: 0.5                # Binarization threshold for SAM3 logits

# --- Dataset ---
data_root: "/path/to/CULane_cropped_left"
split: "test"                      # "train" | "test"
start_frame: 0                     # Skip first N frames (0 = start from beginning)
max_sequences: null                # null = all; integer = quick test
max_frames_per_sequence: null

# --- Evaluation ---
iou_thresholds: [0.3, 0.5]
line_width_px: 30                  # GT polyline render thickness (CULane standard = 30px)

# --- Fragment merging ---
min_mask_area: 1000
elongation_ratio_min: 5.0
fragment_angle_tolerance_deg: 20.0
collinearity_dist_px: 80.0
max_predicted_lanes: 5
dedup_iou_threshold: 0.5

# --- Pipeline ---
mode: "image"                      # "image" | "video" | "both"
device: "cuda"
output_dir: "./results"
visualize: false
vis_max_images: 100

# --- Video mode ---
video_chunk_size: 30               # Frames per chunk
video_chunk_overlap: 5             # Overlap between chunks

# --- Output ---
save_per_image_results: true
cache_dir: null                    # Directory to save/load raw SAM3 masks (.npz). null = disabled.
```

---

## Quick Start

### Smoke test (5 sequences)

```bash
python run.py --mode image --max-sequences 5 --log-level DEBUG
```

### Full evaluation — margin 30 px

```bash
python run.py --mode image --line-width 30 --output-dir ./results/margin30
```

### Full evaluation — margin 50 px

```bash
python run.py --mode image --line-width 50 --output-dir ./results/margin50
```

### Start from a specific frame (to inspect results mid-dataset)

```bash
python run.py --start-frame 1000 --max-frames 50 --visualize
```

### Video mode (SAM3 temporal tracking)

```bash
python run.py --mode video --line-width 30 --output-dir ./results/video_margin30
```

In video mode, SAM3 propagates lane detections across frames using `Sam3VideoModel`, assigning consistent `track_id`s. Long sequences are automatically split into overlapping chunks (`video_chunk_size` / `video_chunk_overlap`).

### Compare image vs video mode

```bash
python run.py --mode both --line-width 30 --output-dir ./results/both_margin30
```

### Cache SAM3 outputs (avoid re-running the model)

```bash
# First run: SAM3 runs and saves masks to ./cache_sam3/
python run.py --cache-dir ./cache_sam3

# Subsequent runs: loads from cache, no SAM3 inference
python run.py --cache-dir ./cache_sam3 --min-mask-area 2000
python run.py --cache-dir ./cache_sam3 --min-mask-area 500
```

Each frame's raw SAM3 masks are saved as a compressed `.npz` (~50–200 KB/frame). Useful for iterating on merge/filter parameters without re-running the model.

---

## Output

```
results/margin30/
└── image_mode/
    ├── metrics.txt        # Human-readable summary
    ├── metrics.json       # Machine-readable metrics
    └── results.json       # Per-image results (TP/FP/FN, IoU, coverage per frame)
```

Example `metrics.txt`:

```
========================================================================
Mode: image  |  Images: 10770  |  Seqs: 1
========================================================================
--- IoU-based (lane-level matching) ---
Threshold        P       R      F1   ImgAcc      TP      FP      FN
------------------------------------------------------------------------
IoU >= 0.3    0.6234  0.5891  0.6058   0.7123    6341    3829    4429
IoU >= 0.5    0.5812  0.5103  0.5435   0.6401    5496    3953    5274
------------------------------------------------------------------------
Mean IoU left: 0.4823  |  Mean IoU right: 0.4612

--- Coverage-based (robust to dashed/discontinuous lanes) ---
Threshold      CovP    CovR   CovF1
------------------------------------------------------------------------
IoU >= 0.3    0.8123  0.6734  0.7364
IoU >= 0.5    0.8123  0.6734  0.7364
------------------------------------------------------------------------
Inference:  284.3 ms/frame  |  Processing: 1.2 ms/frame
```

---

## CLI Reference

```bash
python run.py [OPTIONS]
```

| Option | Default | Description |
|--------|---------|-------------|
| `--config PATH` | `config.yaml` | YAML config file |
| `--mode` | from config | `image` \| `video` \| `both` |
| `--data-root PATH` | from config | Root of CULane dataset |
| `--split` | from config | `train` \| `test` |
| `--output-dir PATH` | `./results` | Where to save results |
| `--start-frame N` | `0` | Skip first N frames globally |
| `--max-sequences N` | all | Limit sequences (quick tests) |
| `--max-frames N` | all | Limit frames per sequence |
| `--device` | `cuda` | `cuda` \| `cpu` |
| `--prompt TEXT` | from config | Text prompt for SAM3 |
| `--line-width PX` | `30` | GT polyline thickness in pixels |
| `--iou-thresholds F F` | `0.3 0.5` | IoU thresholds to evaluate |
| `--score-threshold F` | `0.5` | Min SAM3 confidence score |
| `--min-mask-area N` | `1000` | Min pixel area to keep a mask |
| `--cache-dir PATH` | disabled | Save/load raw SAM3 masks as .npz |
| `--visualize` | off | Save overlay images with legend |
| `--log-level` | `INFO` | `DEBUG` \| `INFO` \| `WARNING` |

---

## How the Evaluation Works

### 1. Ground Truth Rendering

Each `.lines.txt` polyline is drawn onto a binary mask at `line_width_px` thickness using `cv2.polylines`. This is the standard CULane "margin" approach.

### 2. Fragment Merging (dashed lane handling)

SAM3 detects each dash of a dashed lane as a separate mask. The merge pipeline groups them into a single lane prediction:

1. **Area filter**: drop masks smaller than `min_mask_area` px
2. **Elongation filter**: drop blob-shaped masks (PCA eigenvalue ratio < `elongation_ratio_min`)
3. **PCA angle**: compute principal orientation of each fragment
4. **Grouping**: merge fragments with similar angle (±`fragment_angle_tolerance_deg`) whose centroids are collinear (distance ≤ `collinearity_dist_px` to fitted line)
5. **IoU deduplication**: fuse any two merged masks with IoU ≥ `dedup_iou_threshold` (catches duplicates from curved or partially occluded lanes)

### 3. Hungarian Matching (IoU-based)

For each frame, an N×M IoU matrix is built (N predicted masks, M ≤ 2 GT lanes).  
`scipy.optimize.linear_sum_assignment` finds the optimal 1-to-1 assignment maximising total IoU.

| Case | Counts as |
|------|-----------|
| Matched pair with IoU ≥ threshold | TP |
| Predicted mask unmatched or IoU < threshold | FP |
| GT lane unmatched or IoU < threshold | FN |

```
Precision      = TP / (TP + FP)
Recall         = TP / (TP + FN)
F1             = 2·P·R / (P + R)
Image Accuracy = % frames where all GT lanes detected (FN = 0)
```

### 4. Coverage Metric (discontinuous lane robustness)

Because SAM3 detects the actual painted pixels (thin, possibly discontinuous), pixel-level IoU against a 30px GT band can be low even for a correct detection. The coverage metric avoids this by using the GT band as a tolerance zone:

```
Union of all pred masks for this frame:
  pred_union = mask_0 OR mask_1 OR ... OR mask_N

CoverageRecall    = |pred_union ∩ GT_band| / |GT_band|
                    "what fraction of the GT band does the pred cover?"

CoveragePrecision = |pred_union ∩ GT_band| / |pred_union|
                    "what fraction of the pred falls inside the GT band?"

CoverageF1        = harmonic mean of CovR and CovP
```

This is independent of prediction thickness and handles dashed lanes naturally.

---

## Legacy Code (`SAM3_LaneDetection/`)

Original working prototype used as reference:

| File | Purpose |
|------|---------|
| `infer_visualize.py` | SAM3 inference + optional ML filter + per-mask IoU vs GT |
| `train_ml_filter.py` | Trains a classifier (RandomForest/GradientBoosting) to filter noisy masks |
| `best_classifier_label30.pkl` | Pre-trained classifier (IoU threshold = 0.3) |

The legacy code evaluates each raw SAM3 mask independently (no fragment merging). The pre-trained ML classifier is a candidate for integration as an additional filtering stage.
