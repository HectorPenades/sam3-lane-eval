"""
evaluation.py — IoU computation, Hungarian matching, and metrics aggregation.

Per-image evaluation:
  - N predicted merged masks (variable, from SAM3 + fragment merge)
  - M GT lane masks rendered at 30px (M ≤ 2: left and/or right)
  - Hungarian matching (scipy.optimize.linear_sum_assignment) on IoU matrix
  - Per IoU threshold: TP (matched GT), FP (unmatched pred), FN (unmatched GT)

Metrics:
  - Line-level Precision, Recall, F1
  - Image-level Accuracy (image correct iff fn == 0 for all GT lanes)
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment


# ---------------------------------------------------------------------------
# IoU utilities
# ---------------------------------------------------------------------------

def mask_iou(pred: np.ndarray, gt: np.ndarray) -> float:
    """Compute IoU between two binary masks. Returns 0.0 if both empty."""
    inter = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()
    if union == 0:
        return 0.0
    return float(inter) / float(union)


def mask_coverage(pred: np.ndarray, gt_band: np.ndarray) -> Tuple[float, float]:
    """
    Coverage-based precision/recall using the GT band as tolerance zone.

    The GT band is a thick rendered polyline (e.g. 30px). A pred pixel is
    "valid" if it falls inside this band. This is robust to:
      - Discontinuous pred masks (dashed lanes): all dashes in the right place
        are counted, gaps don't matter.
      - Variable pred thickness: thin or thick pred pixels are treated equally.
      - Pred shorter/longer than GT: partial coverage is penalised only via recall.

    Returns:
        coverage_recall    = |pred ∩ gt_band| / |gt_band|
            "what fraction of the GT band does the pred cover?"
        coverage_precision = |pred ∩ gt_band| / |pred|
            "what fraction of the pred falls inside the GT band?"
    """
    inter = float(np.logical_and(pred, gt_band).sum())
    gt_area = float(gt_band.sum())
    pred_area = float(pred.sum())
    recall = inter / gt_area if gt_area > 0 else 0.0
    precision = inter / pred_area if pred_area > 0 else 0.0
    return recall, precision


def build_iou_matrix(
    pred_masks: List[np.ndarray],
    gt_masks: List[np.ndarray],
) -> np.ndarray:
    """
    Build N×M IoU matrix where N = len(pred_masks), M = len(gt_masks).
    """
    n, m = len(pred_masks), len(gt_masks)
    iou_mat = np.zeros((n, m), dtype=np.float32)
    for i, pm in enumerate(pred_masks):
        for j, gm in enumerate(gt_masks):
            iou_mat[i, j] = mask_iou(pm, gm)
    return iou_mat


# ---------------------------------------------------------------------------
# Per-image result
# ---------------------------------------------------------------------------

@dataclass
class ThresholdResult:
    tp: int = 0
    fp: int = 0
    fn: int = 0
    image_correct: bool = False  # True iff fn == 0 (all GT lanes detected)
    matched_ious: List[float] = field(default_factory=list)  # IoU of each TP match
    # Coverage metric (independent of IoU threshold — same value for all thresholds,
    # stored here for convenience of aggregation)
    coverage_recall: float = 0.0     # fraction of GT band covered by pred
    coverage_precision: float = 0.0  # fraction of pred inside GT band
    coverage_f1: float = 0.0


@dataclass
class ImageResult:
    image_path: str
    sequence_id: str
    gt_left_present: bool
    gt_right_present: bool
    num_gt_lanes: int         # 0, 1, or 2
    num_pred_groups: int      # number of predicted merged groups
    # IoU per GT lane (None if no matching pred)
    left_iou: Optional[float]
    right_iou: Optional[float]
    # Per threshold
    per_threshold: Dict[float, ThresholdResult] = field(default_factory=dict)
    inference_ms: float = 0.0
    processing_ms: float = 0.0

    def to_dict(self) -> dict:
        d = asdict(self)
        # Convert float keys to strings for JSON compatibility
        d["per_threshold"] = {
            str(t): asdict(v) for t, v in self.per_threshold.items()
        }
        return d


# ---------------------------------------------------------------------------
# Per-image evaluation
# ---------------------------------------------------------------------------

def evaluate_image(
    pred_masks: List[np.ndarray],
    gt_left_mask: np.ndarray,
    gt_right_mask: np.ndarray,
    iou_thresholds: List[float],
    image_path: str = "",
    sequence_id: str = "",
    inference_ms: float = 0.0,
    processing_ms: float = 0.0,
) -> ImageResult:
    """
    Evaluate one frame: match N predicted masks against up to 2 GT lane masks.

    Args:
        pred_masks: List of binary H×W masks from fragment merging (variable N).
        gt_left_mask: Binary H×W GT mask for left lane (all zeros = absent).
        gt_right_mask: Binary H×W GT mask for right lane (all zeros = absent).
        iou_thresholds: e.g. [0.3, 0.5]
        image_path, sequence_id: metadata for logging.
        inference_ms, processing_ms: timing info.
    """
    gt_left_present = bool(gt_left_mask.any())
    gt_right_present = bool(gt_right_mask.any())

    # Collect non-trivial GT masks
    gt_masks = []
    gt_labels = []  # "left" or "right"
    if gt_left_present:
        gt_masks.append(gt_left_mask)
        gt_labels.append("left")
    if gt_right_present:
        gt_masks.append(gt_right_mask)
        gt_labels.append("right")

    num_gt = len(gt_masks)
    num_pred = len(pred_masks)

    # Compute IoU of each pred vs GT for reporting (regardless of threshold)
    left_iou: Optional[float] = None
    right_iou: Optional[float] = None

    # Build IoU matrix (only if both pred and gt non-empty)
    if num_pred > 0 and num_gt > 0:
        iou_mat = build_iou_matrix(pred_masks, gt_masks)
        # Hungarian matching (maximise IoU = minimise 1-IoU)
        pred_idx, gt_idx = linear_sum_assignment(1.0 - iou_mat)
        # Report IoU per GT lane
        for pi, gi in zip(pred_idx, gt_idx):
            lbl = gt_labels[gi]
            iou_val = float(iou_mat[pi, gi])
            if lbl == "left":
                left_iou = iou_val
            else:
                right_iou = iou_val
    else:
        pred_idx = np.array([], dtype=int)
        gt_idx = np.array([], dtype=int)
        iou_mat = np.zeros((num_pred, num_gt), dtype=np.float32)

    # --- Coverage metric (pred union vs each GT band) ---
    # Union of all pred masks for this frame: dashed lane = multiple merged
    # fragments → treated as one detection for coverage purposes.
    if num_pred > 0 and num_gt > 0:
        pred_union = np.zeros_like(gt_masks[0], dtype=np.uint8)
        for pm in pred_masks:
            pred_union = np.logical_or(pred_union, pm).astype(np.uint8)

        cov_recalls, cov_precisions = [], []
        for gm in gt_masks:
            cr, cp = mask_coverage(pred_union, gm)
            cov_recalls.append(cr)
            cov_precisions.append(cp)
        mean_cov_recall = float(np.mean(cov_recalls))
        mean_cov_precision = float(np.mean(cov_precisions))
    elif num_gt == 0:
        # No GT: coverage not applicable
        mean_cov_recall = 0.0
        mean_cov_precision = 1.0  # nothing to miss
    else:
        # GT exists but no pred → zero coverage
        mean_cov_recall = 0.0
        mean_cov_precision = 0.0

    denom = mean_cov_precision + mean_cov_recall
    mean_cov_f1 = (2 * mean_cov_precision * mean_cov_recall / denom) if denom > 0 else 0.0

    # --- Per threshold evaluation (existing IoU-based) ---
    per_threshold: Dict[float, ThresholdResult] = {}
    for t in iou_thresholds:
        tp = fp = fn = 0
        matched_pred = set()
        matched_gt = set()
        matched_ious = []

        if num_pred > 0 and num_gt > 0:
            for pi, gi in zip(pred_idx, gt_idx):
                iou_val = float(iou_mat[pi, gi])
                if iou_val >= t:
                    tp += 1
                    matched_pred.add(int(pi))
                    matched_gt.add(int(gi))
                    matched_ious.append(iou_val)

        fp = num_pred - len(matched_pred)
        fn = num_gt - len(matched_gt)
        image_correct = (fn == 0) if num_gt > 0 else True

        per_threshold[t] = ThresholdResult(
            tp=tp, fp=fp, fn=fn,
            image_correct=image_correct,
            matched_ious=matched_ious,
            coverage_recall=mean_cov_recall,
            coverage_precision=mean_cov_precision,
            coverage_f1=mean_cov_f1,
        )

    return ImageResult(
        image_path=image_path,
        sequence_id=sequence_id,
        gt_left_present=gt_left_present,
        gt_right_present=gt_right_present,
        num_gt_lanes=num_gt,
        num_pred_groups=num_pred,
        left_iou=left_iou,
        right_iou=right_iou,
        per_threshold=per_threshold,
        inference_ms=inference_ms,
        processing_ms=processing_ms,
    )


# ---------------------------------------------------------------------------
# Aggregated metrics
# ---------------------------------------------------------------------------

@dataclass
class AggregatedMetrics:
    mode: str
    n_images: int
    n_sequences: int
    # Per threshold: {0.3: {...}, 0.5: {...}}
    per_threshold: Dict[float, dict] = field(default_factory=dict)
    mean_iou_left: float = 0.0   # mean over frames where GT left present
    mean_iou_right: float = 0.0  # mean over frames where GT right present
    mean_inference_ms: float = 0.0
    mean_processing_ms: float = 0.0

    def to_dict(self) -> dict:
        d = asdict(self)
        d["per_threshold"] = {str(k): v for k, v in self.per_threshold.items()}
        return d

    def summary_str(self) -> str:
        lines = [
            f"\n{'='*72}",
            f"Mode: {self.mode}  |  Images: {self.n_images}  |  Seqs: {self.n_sequences}",
            f"{'='*72}",
            f"--- IoU-based (lane-level matching) ---",
            f"{'Threshold':<12} {'P':>7} {'R':>7} {'F1':>7} {'ImgAcc':>8} {'TP':>7} {'FP':>7} {'FN':>7}",
            f"{'-'*72}",
        ]
        for t, m in sorted(self.per_threshold.items()):
            lines.append(
                f"IoU >= {t:<6} "
                f"{m['precision']:>7.4f} "
                f"{m['recall']:>7.4f} "
                f"{m['f1']:>7.4f} "
                f"{m['image_accuracy']:>8.4f} "
                f"{m['total_tp']:>7} "
                f"{m['total_fp']:>7} "
                f"{m['total_fn']:>7}"
            )
        lines.append(f"{'-'*72}")
        lines.append(f"Mean IoU left: {self.mean_iou_left:.4f}  |  Mean IoU right: {self.mean_iou_right:.4f}")
        lines.append(f"")
        lines.append(f"--- Coverage-based (robust to dashed/discontinuous lanes) ---")
        lines.append(f"{'Threshold':<12} {'CovP':>7} {'CovR':>7} {'CovF1':>7}  (pred∩GT_band metrics)")
        lines.append(f"{'-'*72}")
        for t, m in sorted(self.per_threshold.items()):
            lines.append(
                f"IoU >= {t:<6} "
                f"{m['coverage_precision']:>7.4f} "
                f"{m['coverage_recall']:>7.4f} "
                f"{m['coverage_f1']:>7.4f}"
            )
        lines.append(f"{'-'*72}")
        lines.append(f"Inference:  {self.mean_inference_ms:.1f} ms/frame  |  Processing: {self.mean_processing_ms:.1f} ms/frame")
        return "\n".join(lines)


def aggregate_results(
    image_results: List[ImageResult],
    mode: str,
    n_sequences: int,
    iou_thresholds: List[float],
) -> AggregatedMetrics:
    """
    Aggregate per-image results into Precision/Recall/F1/ImageAccuracy.
    Images with num_gt_lanes == 0 are excluded from image_accuracy but
    FP from those images still count.
    """
    n_images = len(image_results)

    # Collect left/right IoU for frames where GT is present
    left_ious = [r.left_iou for r in image_results
                 if r.gt_left_present and r.left_iou is not None]
    right_ious = [r.right_iou for r in image_results
                  if r.gt_right_present and r.right_iou is not None]

    mean_iou_left = float(np.mean(left_ious)) if left_ious else 0.0
    mean_iou_right = float(np.mean(right_ious)) if right_ious else 0.0

    inf_times = [r.inference_ms for r in image_results]
    proc_times = [r.processing_ms for r in image_results]

    per_threshold = {}
    images_with_gt = [r for r in image_results if r.num_gt_lanes > 0]

    for t in iou_thresholds:
        total_tp = sum(r.per_threshold[t].tp for r in image_results)
        total_fp = sum(r.per_threshold[t].fp for r in image_results)
        total_fn = sum(r.per_threshold[t].fn for r in image_results)

        precision = total_tp / max(total_tp + total_fp, 1)
        recall = total_tp / max(total_tp + total_fn, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-9)

        img_acc = (
            sum(int(r.per_threshold[t].image_correct) for r in images_with_gt)
            / len(images_with_gt)
        ) if images_with_gt else 0.0

        # Coverage metrics: mean over images that have GT
        cov_recalls = [r.per_threshold[t].coverage_recall for r in images_with_gt]
        cov_precisions = [r.per_threshold[t].coverage_precision for r in images_with_gt]
        cov_f1s = [r.per_threshold[t].coverage_f1 for r in images_with_gt]
        mean_cov_recall = float(np.mean(cov_recalls)) if cov_recalls else 0.0
        mean_cov_precision = float(np.mean(cov_precisions)) if cov_precisions else 0.0
        mean_cov_f1 = float(np.mean(cov_f1s)) if cov_f1s else 0.0

        per_threshold[t] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "image_accuracy": img_acc,
            "total_tp": total_tp,
            "total_fp": total_fp,
            "total_fn": total_fn,
            "n_images_with_gt": len(images_with_gt),
            # Coverage (robust to discontinuous lanes and variable pred thickness)
            "coverage_recall": mean_cov_recall,
            "coverage_precision": mean_cov_precision,
            "coverage_f1": mean_cov_f1,
        }

    return AggregatedMetrics(
        mode=mode,
        n_images=n_images,
        n_sequences=n_sequences,
        per_threshold=per_threshold,
        mean_iou_left=mean_iou_left,
        mean_iou_right=mean_iou_right,
        mean_inference_ms=float(np.mean(inf_times)) if inf_times else 0.0,
        mean_processing_ms=float(np.mean(proc_times)) if proc_times else 0.0,
    )


# ---------------------------------------------------------------------------
# Comparison table (for mode="both")
# ---------------------------------------------------------------------------

def comparison_str(metrics_dict: Dict[str, AggregatedMetrics]) -> str:
    """Generate side-by-side comparison table for image vs video modes."""
    thresholds = sorted(set(
        t for m in metrics_dict.values() for t in m.per_threshold
    ))
    lines = [
        "\n" + "="*80,
        "SAM3 Lane Detection — Mode Comparison",
        "="*80,
    ]
    header = f"{'Mode':<12}"
    for t in thresholds:
        header += f"  P@{t:<4} R@{t:<4} F1@{t:<4} Acc@{t:<4}"
    lines.append(header)
    lines.append("-"*80)

    for mode_name, m in sorted(metrics_dict.items()):
        row = f"{mode_name:<12}"
        for t in thresholds:
            p = m.per_threshold.get(t, {})
            row += (
                f"  {p.get('precision', 0):.3f}  "
                f"{p.get('recall', 0):.3f}  "
                f"{p.get('f1', 0):.3f}  "
                f"{p.get('image_accuracy', 0):.3f}"
            )
        lines.append(row)

    lines.append("="*80)
    return "\n".join(lines)


def save_results(
    image_results: List[ImageResult],
    metrics: AggregatedMetrics,
    output_dir: str,
    save_per_image: bool = True,
):
    """Save results.json and metrics.json to output_dir."""
    os.makedirs(output_dir, exist_ok=True)

    metrics_path = os.path.join(output_dir, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics.to_dict(), f, indent=2)

    metrics_txt = os.path.join(output_dir, "metrics.txt")
    with open(metrics_txt, "w") as f:
        f.write(metrics.summary_str())

    if save_per_image:
        results_path = os.path.join(output_dir, "results.json")
        data = {
            "config_mode": metrics.mode,
            "n_images": metrics.n_images,
            "images": [r.to_dict() for r in image_results],
        }
        with open(results_path, "w") as f:
            json.dump(data, f, indent=2)
