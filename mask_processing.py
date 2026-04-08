"""
mask_processing.py — Fragment merging + GT mask rendering.

Fragment merging pipeline:
  1. Filter noise (area, elongation)
  2. Compute PCA angle + centroid per mask
  3. Greedy grouping: same angle + collinear centroids
  4. Merge pixel-wise (OR) within each group
  5. Return N merged masks (variable, capped at max_predicted_lanes)

GT rendering:
  - Draw .lines.txt polyline at 30px thickness → binary mask for IoU comparison
"""
from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from sam3_interface import MaskResult

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# GT mask rendering
# ---------------------------------------------------------------------------

def render_gt_mask(
    lane_points: Optional[np.ndarray],
    hw: Tuple[int, int],
    line_width: int = 30,
) -> np.ndarray:
    """
    Convert GT lane polyline to a binary mask.
    Args:
        lane_points: (N, 2) float32 [x, y] pairs, or None.
        hw: (height, width) of the output mask.
        line_width: polyline thickness in pixels.
    Returns:
        uint8 H×W mask with 1 on line pixels, 0 elsewhere.
    """
    mask = np.zeros(hw, dtype=np.uint8)
    if lane_points is None or len(lane_points) < 2:
        return mask

    pts = lane_points.astype(np.int32)
    # Clip to image bounds
    pts[:, 0] = np.clip(pts[:, 0], 0, hw[1] - 1)
    pts[:, 1] = np.clip(pts[:, 1], 0, hw[0] - 1)

    cv2.polylines(
        mask,
        [pts[:, np.newaxis, :]],
        isClosed=False,
        color=1,
        thickness=line_width,
    )
    return mask


# ---------------------------------------------------------------------------
# Helper: PCA angle of a binary mask
# ---------------------------------------------------------------------------

def _pca_angle(mask: np.ndarray) -> Tuple[float, np.ndarray]:
    """
    Compute principal axis angle (degrees, [0, 180)) and centroid of mask pixels.
    Returns (angle_deg, centroid_xy).
    """
    ys, xs = np.where(mask > 0)
    centroid = np.array([xs.mean(), ys.mean()], dtype=np.float64)

    pts = np.stack([xs, ys], axis=1).astype(np.float64)
    pts -= centroid
    cov = (pts.T @ pts) / max(len(pts) - 1, 1)
    # eigh is stable for symmetric 2x2
    _, eigvecs = np.linalg.eigh(cov)
    principal = eigvecs[:, -1]  # largest eigenvalue → principal axis
    angle_deg = float(np.degrees(np.arctan2(principal[1], principal[0]))) % 180.0
    return angle_deg, centroid


def _angular_diff(a: float, b: float) -> float:
    """Unsigned angular difference in [0, 90] accounting for 0/180 wrap."""
    d = abs(a - b) % 180.0
    return min(d, 180.0 - d)


def _elongation(mask: np.ndarray) -> float:
    """
    PCA eigenvalue ratio: largest_eigenvalue / smallest_eigenvalue.
    Orientation-invariant elongation measure. Returns 1.0 for square blobs.
    A thin line has a large ratio; a circle has ratio ≈ 1.
    """
    ys, xs = np.where(mask > 0)
    if len(xs) < 4:
        return 0.0
    pts = np.stack([xs, ys], axis=1).astype(np.float64)
    pts -= pts.mean(axis=0)
    cov = (pts.T @ pts) / max(len(pts) - 1, 1)
    eigenvalues = np.linalg.eigh(cov)[0]  # ascending order
    return float(eigenvalues[-1]) / max(float(eigenvalues[0]), 1e-6)


def _mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    """Pixel IoU between two binary masks. Local copy to avoid circular import."""
    inter = int(np.logical_and(a, b).sum())
    union = int(np.logical_or(a, b).sum())
    return inter / union if union > 0 else 0.0


def _dedup_merged(masks: List[np.ndarray], iou_threshold: float) -> List[np.ndarray]:
    """
    Merge pairs of already-grouped masks that still overlap significantly.

    Uses union-find to cluster masks with pairwise IoU >= iou_threshold,
    then OR-merges each cluster into one mask.

    This handles cases where the greedy angle+collinearity grouping misses
    duplicate detections of the same physical lane (e.g. two near-complete
    masks with slightly different PCA angles on a mildly curved lane).
    """
    n = len(masks)
    if n <= 1:
        return masks

    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(n):
        for j in range(i + 1, n):
            if _mask_iou(masks[i], masks[j]) >= iou_threshold:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[ri] = rj

    groups: Dict[int, np.ndarray] = {}
    for i in range(n):
        root = find(i)
        if root not in groups:
            groups[root] = masks[i].copy()
        else:
            groups[root] |= masks[i]

    return list(groups.values())


# ---------------------------------------------------------------------------
# Fragment group
# ---------------------------------------------------------------------------

class _FragmentGroup:
    def __init__(self, mask: np.ndarray, angle: float, centroid: np.ndarray):
        self.masks: List[np.ndarray] = [mask]
        self.angles: List[float] = [angle]
        self.centroids: List[np.ndarray] = [centroid]
        self.mean_angle: float = angle
        self.fit_a: float = 0.0  # y→x linear fit: x = a*y + b
        self.fit_b: float = float(centroid[0])
        self._has_fit: bool = False  # True once we have >= 2 centroids
        self._update_fit()

    def add(self, mask: np.ndarray, angle: float, centroid: np.ndarray):
        self.masks.append(mask)
        self.angles.append(angle)
        self.centroids.append(centroid)
        self._update_fit()

    def _update_fit(self):
        self.mean_angle = float(np.mean(self.angles))
        if len(self.centroids) >= 2:
            cx = np.array([c[0] for c in self.centroids])
            cy = np.array([c[1] for c in self.centroids])
            # Fit x = a*y + b  (handles near-vertical lanes better than y=ax+b)
            try:
                coeffs = np.polyfit(cy, cx, 1)
                self.fit_a, self.fit_b = float(coeffs[0]), float(coeffs[1])
                self._has_fit = True
            except np.linalg.LinAlgError:
                pass
        else:
            # Single centroid: use mask angle to estimate the line direction
            # x = a*y + b  →  a = cos(θ)/sin(θ) if sin(θ) != 0
            theta = np.radians(self.mean_angle)
            sin_t = np.sin(theta)
            cos_t = np.cos(theta)
            cx0, cy0 = float(self.centroids[0][0]), float(self.centroids[0][1])
            if abs(sin_t) > 0.05:  # not purely horizontal
                self.fit_a = cos_t / sin_t
            else:
                self.fit_a = 0.0  # treat as vertical: x = const
            self.fit_b = cx0 - self.fit_a * cy0
            self._has_fit = False

    def dist_to_line(self, centroid: np.ndarray) -> float:
        """Point-to-line distance: x = a*y + b → |x - (a*y + b)| / sqrt(1+a^2)."""
        cx, cy = float(centroid[0]), float(centroid[1])
        return abs(cx - (self.fit_a * cy + self.fit_b)) / np.sqrt(1.0 + self.fit_a ** 2)

    @property
    def total_area(self) -> int:
        return sum(int(m.sum()) for m in self.masks)

    def merged_mask(self, hw: Tuple[int, int]) -> np.ndarray:
        result = np.zeros(hw, dtype=np.uint8)
        for m in self.masks:
            if m.shape == hw:
                result |= m
            else:
                # Resize if shape mismatch (shouldn't happen but be safe)
                m_res = cv2.resize(m, (hw[1], hw[0]), interpolation=cv2.INTER_NEAREST)
                result |= m_res
        return result


# ---------------------------------------------------------------------------
# Main fragment merging function
# ---------------------------------------------------------------------------

def merge_fragments(
    result: MaskResult,
    config,
) -> List[np.ndarray]:
    """
    Merge SAM3 mask fragments belonging to the same lane line.

    Args:
        result: MaskResult from SAM3 (N raw masks).
        config: PipelineConfig with merging parameters.

    Returns:
        List of merged binary masks (one per detected lane group).
        Length is variable (0 to config.max_predicted_lanes).
    """
    hw = result.image_hw
    if not result.masks:
        return []

    # --- Step 1: Filter noise ---
    surviving = []
    for mask in result.masks:
        area = int(mask.sum())
        if area < config.min_mask_area:
            continue
        elong = _elongation(mask)
        if elong < config.elongation_ratio_min:
            continue
        surviving.append(mask)

    if not surviving:
        logger.debug("No masks survived filtering (area/elongation).")
        return []

    # --- Step 2: PCA angle + centroid ---
    features = []
    for mask in surviving:
        angle, centroid = _pca_angle(mask)
        features.append((mask, angle, centroid))

    # --- Step 3: Greedy grouping ---
    angle_tol = config.fragment_angle_tolerance_deg
    col_dist = config.collinearity_dist_px
    groups: List[_FragmentGroup] = []

    for mask, angle, centroid in features:
        best_group: Optional[_FragmentGroup] = None
        best_dist = float("inf")

        for g in groups:
            if _angular_diff(angle, g.mean_angle) > angle_tol:
                continue
            dist = g.dist_to_line(centroid)
            if dist <= col_dist and dist < best_dist:
                best_dist = dist
                best_group = g

        if best_group is not None:
            best_group.add(mask, angle, centroid)
        else:
            groups.append(_FragmentGroup(mask, angle, centroid))

    # --- Step 4: Sort by area, apply cap ---
    groups.sort(key=lambda g: g.total_area, reverse=True)
    cap = config.max_predicted_lanes
    if cap > 0:
        groups = groups[:cap]

    # --- Step 5: Merge pixels per group ---
    merged = [g.merged_mask(hw) for g in groups]

    # --- Step 6: IoU-based deduplication of merged masks ---
    # After grouping, two resulting masks may still overlap heavily if they both
    # cover nearly the same physical lane (e.g. two full-length detections with
    # slightly different PCA angles that exceeded the angle tolerance).
    # Merging them prevents one from becoming a spurious false positive.
    if len(merged) > 1 and getattr(config, "dedup_iou_threshold", 0.0) > 0:
        merged = _dedup_merged(merged, config.dedup_iou_threshold)
        merged.sort(key=lambda m: int(m.sum()), reverse=True)

    return merged


# ---------------------------------------------------------------------------
# Temporal consistency for video mode
# ---------------------------------------------------------------------------

def assign_tracks_to_lanes(
    result: MaskResult,
    track_ids: List[int],
    config,
    prev_assignment: Optional[Dict[int, str]] = None,
) -> Tuple[List[np.ndarray], Dict[int, str]]:
    """
    For video mode: merge fragments using track_id consistency across frames.

    Groups masks by track_id (each track = one lane fragment across time).
    Then merges fragments of the same track, and re-runs spatial grouping
    on track-level masks if multiple tracks look like the same lane.

    Returns:
        merged_masks: List of merged lane masks.
        new_assignment: Updated {track_id: "left"/"right"} mapping.
    """
    if not result.masks or not track_ids:
        return [], prev_assignment or {}

    hw = result.image_hw
    track_masks: Dict[int, List[np.ndarray]] = {}
    for mask, tid in zip(result.masks, track_ids):
        track_masks.setdefault(tid, []).append(mask)

    # Merge within each track
    track_merged: Dict[int, np.ndarray] = {}
    for tid, masks in track_masks.items():
        combined = np.zeros(hw, dtype=np.uint8)
        for m in masks:
            combined |= m
        track_merged[tid] = combined

    # Use spatial grouping on track-level masks to handle over-segmentation
    from sam3_interface import MaskResult as MR
    track_result = MR(
        masks=list(track_merged.values()),
        scores=[1.0] * len(track_merged),
        image_hw=hw,
    )
    merged_masks = merge_fragments(track_result, config)

    # Build new assignment: assign left/right by x-centroid
    new_assignment = {}
    cx_list = []
    for m in merged_masks:
        ys, xs = np.where(m > 0)
        cx = float(xs.mean()) if len(xs) > 0 else 0.0
        cx_list.append(cx)

    # Sort by x-centroid for consistent assignment
    order = sorted(range(len(merged_masks)), key=lambda i: cx_list[i])
    for rank, idx in enumerate(order):
        label = "left" if rank == 0 and cx_list[idx] < 820 else "right"
        if rank == 0 and cx_list[idx] >= 820:
            label = "right"
        new_assignment[idx] = label

    return merged_masks, new_assignment
