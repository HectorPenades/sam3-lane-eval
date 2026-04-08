"""
pipeline.py — Batch evaluation pipeline orchestrator.

Handles two execution paths:
  - Image mode: each frame processed independently with ImageModeSAM3
  - Video mode: video sequences processed with VideoModeSAM3 + tracking

Both modes use the same mask_processing and evaluation modules.
"""
from __future__ import annotations

import logging
import os
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from tqdm import tqdm

from config import PipelineConfig
from dataset import CULaneDataset, LaneAnnotation, VideoSequence
from evaluation import (
    AggregatedMetrics,
    ImageResult,
    aggregate_results,
    comparison_str,
    evaluate_image,
    save_results,
)
from mask_processing import merge_fragments, render_gt_mask
from sam3_interface import ImageModeSAM3, MaskResult, VideoModeSAM3

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Cache: save/load raw SAM3 MaskResult to/from .npz
# ---------------------------------------------------------------------------

def _cache_path(image_path: str, cache_dir: str) -> str:
    """Derive cache file path: cache_dir/<image_rel_stem>.npz"""
    # Use absolute path hash-free: just replace the image root with cache_dir
    # by keeping the relative structure from the dataset root.
    # We use the full absolute path as a flat key to avoid collisions.
    safe = image_path.lstrip("/").replace("/", "__")
    return os.path.join(cache_dir, safe + ".npz")


def _load_cache(image_path: str, cache_dir: str) -> Optional[MaskResult]:
    """Load MaskResult from .npz cache. Returns None if not cached."""
    path = _cache_path(image_path, cache_dir)
    if not os.path.exists(path):
        return None
    try:
        data = np.load(path, allow_pickle=False)
        masks = [data[f"mask_{i}"] for i in range(int(data["n_masks"]))]
        scores = list(data["scores"])
        hw = tuple(int(x) for x in data["image_hw"])
        return MaskResult(masks=masks, scores=scores, image_hw=hw)
    except Exception as e:
        logger.warning(f"Cache load failed for {image_path}: {e}")
        return None


def _save_cache(result: MaskResult, image_path: str, cache_dir: str) -> None:
    """Save MaskResult to .npz cache."""
    path = _cache_path(image_path, cache_dir)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    save_dict = {
        "n_masks": np.array(len(result.masks), dtype=np.int32),
        "scores": np.array(result.scores, dtype=np.float32),
        "image_hw": np.array(result.image_hw, dtype=np.int32),
    }
    for i, m in enumerate(result.masks):
        save_dict[f"mask_{i}"] = m.astype(np.uint8)
    try:
        np.savez_compressed(path, **save_dict)
    except Exception as e:
        logger.warning(f"Cache save failed for {image_path}: {e}")


def _load_image(image_path: str) -> Optional[np.ndarray]:
    """Load image as RGB uint8 numpy array."""
    img = cv2.imread(image_path)
    if img is None:
        logger.warning(f"Failed to load image: {image_path}")
        return None
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _render_gt_masks(
    ann: LaneAnnotation,
    hw: Tuple[int, int],
    line_width: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Render GT left and right lane masks."""
    gt_left = render_gt_mask(ann.left_lane, hw, line_width)
    gt_right = render_gt_mask(ann.right_lane, hw, line_width)
    return gt_left, gt_right


def _save_visualization(
    image: np.ndarray,
    pred_masks: List[np.ndarray],
    gt_left: np.ndarray,
    gt_right: np.ndarray,
    image_path: str,
    output_dir: str,
    mode: str,
):
    """Save overlay: GT lanes (green) + predicted masks (colored) on image."""
    vis = image.copy()

    # GT lanes: green
    gt_overlay = np.zeros_like(vis)
    if gt_left.any():
        gt_overlay[gt_left > 0] = [0, 255, 0]
    if gt_right.any():
        gt_overlay[gt_right > 0] = [0, 200, 0]

    # Predicted masks: different colors per group
    pred_colors = [
        [255, 0, 0],      # red
        [0, 0, 255],      # blue
        [255, 165, 0],    # orange
        [128, 0, 128],    # purple
        [0, 255, 255],    # cyan
    ]
    pred_overlay = np.zeros_like(vis)
    for i, pm in enumerate(pred_masks):
        color = pred_colors[i % len(pred_colors)]
        pred_overlay[pm > 0] = color

    # Alpha blend (original look)
    vis = cv2.addWeighted(vis, 0.6, gt_overlay, 0.4, 0)
    vis = cv2.addWeighted(vis, 0.7, pred_overlay, 0.3, 0)

    vis_bgr = cv2.cvtColor(vis, cv2.COLOR_RGB2BGR)

    # --- Legend + count ---
    n_pred = len(pred_masks)
    n_gt = int(gt_left.any()) + int(gt_right.any())

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.65
    th_text = 1
    line_h = 22
    legend_lines = [f"Det: {n_pred}  GT: {n_gt}", "GT: green"]
    color_names = ["red", "blue", "orange", "purple", "cyan"]
    for i in range(n_pred):
        legend_lines.append(f"Pred {i}: {color_names[i % len(color_names)]}")

    # BGR dot colors matching the overlays above
    dot_colors_bgr = [
        (0, 200, 0),      # GT green
        (0, 200, 0),      # GT green (second legend line)
        (0, 0, 255),      # red
        (255, 0, 0),      # blue
        (0, 165, 255),    # orange
        (128, 0, 128),    # purple
        (255, 255, 0),    # cyan
    ]

    max_w = max(cv2.getTextSize(l, font, scale, th_text)[0][0] for l in legend_lines)
    box_h = line_h * len(legend_lines) + 8
    cv2.rectangle(vis_bgr, (6, 6), (6 + max_w + 22, 6 + box_h), (0, 0, 0), -1)

    for idx, line in enumerate(legend_lines):
        y = 6 + line_h * idx + line_h - 4
        dot_color = dot_colors_bgr[idx] if idx < len(dot_colors_bgr) else (255, 255, 255)
        cv2.circle(vis_bgr, (16, y - 4), 6, dot_color, -1)
        cv2.putText(vis_bgr, line, (28, y), font, scale, (255, 255, 255), th_text, cv2.LINE_AA)

    # Save
    rel = os.path.relpath(image_path)
    out_path = os.path.join(output_dir, "visualizations", mode, rel)
    out_path = out_path.replace(".jpg", "_vis.jpg")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    cv2.imwrite(out_path, vis_bgr)


# ---------------------------------------------------------------------------
# Image mode pipeline
# ---------------------------------------------------------------------------

def run_image_mode(
    model: Optional[ImageModeSAM3],
    dataset: CULaneDataset,
    config: PipelineConfig,
) -> List[ImageResult]:
    """
    Process all frames independently. Returns list of per-image results.

    Cache behaviour (cache_dir in config):
      - If a .npz cache exists for a frame, SAM3 is skipped and masks are loaded
        from disk. This lets you re-run merge/filter/eval without the model.
      - If no cache exists and model is available, SAM3 runs and result is saved.
      - Set cache_dir in config.yaml or via --cache-dir to enable.
    """
    results: List[ImageResult] = []
    vis_count = 0
    cache_dir = getattr(config, "cache_dir", None)

    frames = list(dataset.get_all_frames())
    n_cached = 0
    logger.info(f"Image mode: processing {len(frames)} frames "
                f"(cache_dir={'enabled: ' + cache_dir if cache_dir else 'disabled'}) ...")

    for ann in tqdm(frames, desc="Image mode", unit="frame"):
        image = _load_image(ann.image_path)
        hw = image.shape[:2] if image is not None else (590, 1640)

        if image is None:
            gt_left, gt_right = _render_gt_masks(ann, hw, config.line_width_px)
            results.append(evaluate_image(
                pred_masks=[],
                gt_left_mask=gt_left,
                gt_right_mask=gt_right,
                iou_thresholds=config.iou_thresholds,
                image_path=ann.image_path,
                sequence_id=ann.sequence_id,
            ))
            continue

        # --- SAM3 inference (with cache) ---
        t0 = time.perf_counter()
        sam_result = None

        if cache_dir:
            sam_result = _load_cache(ann.image_path, cache_dir)
            if sam_result is not None:
                n_cached += 1

        if sam_result is None:
            if model is None:
                # Cache miss and no model: emit empty result
                logger.warning(f"No cache and no model for {ann.image_path}, skipping.")
                sam_result = MaskResult(masks=[], scores=[], image_hw=hw)
            else:
                try:
                    sam_result = model.predict(image)
                except Exception as e:
                    logger.error(f"SAM3 inference failed for {ann.image_path}: {e}")
                    sam_result = MaskResult(masks=[], scores=[], image_hw=hw)
                if cache_dir:
                    _save_cache(sam_result, ann.image_path, cache_dir)

        inference_ms = (time.perf_counter() - t0) * 1000

        # Fragment merging + evaluation
        t1 = time.perf_counter()
        pred_masks = merge_fragments(sam_result, config)
        gt_left, gt_right = _render_gt_masks(ann, hw, config.line_width_px)
        processing_ms = (time.perf_counter() - t1) * 1000

        result = evaluate_image(
            pred_masks=pred_masks,
            gt_left_mask=gt_left,
            gt_right_mask=gt_right,
            iou_thresholds=config.iou_thresholds,
            image_path=ann.image_path,
            sequence_id=ann.sequence_id,
            inference_ms=inference_ms,
            processing_ms=processing_ms,
        )
        results.append(result)

        if config.visualize and vis_count < config.vis_max_images:
            _save_visualization(
                image, pred_masks, gt_left, gt_right,
                ann.image_path, config.output_dir, "image_mode"
            )
            vis_count += 1

    if cache_dir:
        logger.info(f"Cache: {n_cached}/{len(frames)} frames loaded from cache, "
                    f"{len(frames) - n_cached} processed by SAM3.")
    return results


# ---------------------------------------------------------------------------
# Video mode pipeline
# ---------------------------------------------------------------------------

def run_video_mode(
    model: VideoModeSAM3,
    dataset: CULaneDataset,
    config: PipelineConfig,
) -> List[ImageResult]:
    """
    Process all sequences with SAM3 video tracking (Sam3VideoModel).

    ALL sequences are treated as consecutive-frame video regardless of directory
    structure — driver_00_30frame frames are real continuous shots and benefit
    from temporal tracking just like clip-based sequences.

    Long sequences are automatically split into overlapping chunks
    (video_chunk_size / video_chunk_overlap in config) to fit GPU memory.
    """
    results: List[ImageResult] = []
    vis_count = 0
    sequences = dataset.get_sequences()

    logger.info(f"Video mode: processing {len(sequences)} sequences with SAM3 tracking ...")

    for seq in tqdm(sequences, desc="Video mode", unit="seq"):
        seq_results = _process_sequence(model, seq, config, vis_count)
        results.extend(seq_results)
        vis_count += sum(
            1 for _ in seq_results
            if config.visualize and vis_count < config.vis_max_images
        )

    return results


def _process_sequence(
    model: VideoModeSAM3,
    seq: VideoSequence,
    config: PipelineConfig,
    vis_count: int,
) -> List[ImageResult]:
    """Process one video sequence."""
    results = []

    if not seq.frames:
        return results

    # Load all frames
    frames_np = []
    valid_anns = []
    for ann in seq.frames:
        img = _load_image(ann.image_path)
        if img is not None:
            frames_np.append(img)
            valid_anns.append(ann)
        else:
            # Can't skip — breaks temporal order. Insert empty gray frame.
            hw = (590, 1640)
            frames_np.append(np.zeros((hw[0], hw[1], 3), dtype=np.uint8))
            valid_anns.append(ann)

    if not frames_np:
        return results

    hw = frames_np[0].shape[:2]

    # SAM3 video inference
    t0 = time.perf_counter()
    try:
        video_result = model.predict_sequence(frames_np, sequence_id=seq.sequence_id)
    except Exception as e:
        logger.error(f"SAM3 video inference failed for {seq.sequence_id}: {e}")
        # Fall back to empty predictions for all frames
        from sam3_interface import VideoMaskResult
        empty_mr = MaskResult(masks=[], scores=[], image_hw=hw)
        video_result = VideoMaskResult(
            frame_results=[empty_mr] * len(frames_np),
            track_ids=[[] for _ in frames_np],
        )
    total_inference_ms = (time.perf_counter() - t0) * 1000
    per_frame_inf_ms = total_inference_ms / max(len(frames_np), 1)

    # Per-frame evaluation
    for fidx, (ann, frame_np, frame_mr, track_ids_frame) in enumerate(zip(
        valid_anns,
        frames_np,
        video_result.frame_results,
        video_result.track_ids,
    )):
        t1 = time.perf_counter()
        pred_masks = merge_fragments(frame_mr, config)
        gt_left, gt_right = _render_gt_masks(ann, hw, config.line_width_px)
        processing_ms = (time.perf_counter() - t1) * 1000

        result = evaluate_image(
            pred_masks=pred_masks,
            gt_left_mask=gt_left,
            gt_right_mask=gt_right,
            iou_thresholds=config.iou_thresholds,
            image_path=ann.image_path,
            sequence_id=ann.sequence_id,
            inference_ms=per_frame_inf_ms,
            processing_ms=processing_ms,
        )
        results.append(result)

        if config.visualize and vis_count < config.vis_max_images:
            _save_visualization(
                frame_np, pred_masks, gt_left, gt_right,
                ann.image_path, config.output_dir, "video_mode"
            )
            vis_count += 1

    return results


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

class EvaluationPipeline:
    """Orchestrates the full batch evaluation pipeline."""

    def __init__(self, config: PipelineConfig):
        self.config = config
        logger.info(f"Loading dataset ({config.split} split) ...")
        self.dataset = CULaneDataset(config)
        stats = self.dataset.stats()
        logger.info(f"Dataset stats: {stats}")

        self._image_model: Optional[ImageModeSAM3] = None
        self._video_model: Optional[VideoModeSAM3] = None

        cache_dir = getattr(config, "cache_dir", None)
        if config.mode in ("image", "both"):
            if cache_dir:
                logger.info(f"Cache dir set: {cache_dir}. SAM3 will only load if cache miss.")
            self._image_model = ImageModeSAM3(config)
        if config.mode in ("video", "both"):
            self._video_model = VideoModeSAM3(config)

    def run(self) -> Dict[str, AggregatedMetrics]:
        config = self.config
        os.makedirs(config.output_dir, exist_ok=True)

        n_seqs = len(self.dataset.get_sequences())
        all_metrics: Dict[str, AggregatedMetrics] = {}

        # --- Image mode ---
        if config.mode in ("image", "both"):
            logger.info("=== Running IMAGE mode ===")
            img_results = run_image_mode(self._image_model, self.dataset, config)
            img_metrics = aggregate_results(
                img_results, mode="image",
                n_sequences=n_seqs,
                iou_thresholds=config.iou_thresholds,
            )
            out_dir = os.path.join(config.output_dir, "image_mode")
            save_results(img_results, img_metrics, out_dir, config.save_per_image_results)
            logger.info(img_metrics.summary_str())
            all_metrics["image"] = img_metrics

        # --- Video mode ---
        if config.mode in ("video", "both"):
            logger.info("=== Running VIDEO mode ===")
            vid_results = run_video_mode(self._video_model, self.dataset, config)
            vid_metrics = aggregate_results(
                vid_results, mode="video",
                n_sequences=n_seqs,
                iou_thresholds=config.iou_thresholds,
            )
            out_dir = os.path.join(config.output_dir, "video_mode")
            save_results(vid_results, vid_metrics, out_dir, config.save_per_image_results)
            logger.info(vid_metrics.summary_str())
            all_metrics["video"] = vid_metrics

        # --- Comparison ---
        if len(all_metrics) > 1:
            comp = comparison_str(all_metrics)
            print(comp)
            comp_path = os.path.join(config.output_dir, "comparison.txt")
            with open(comp_path, "w") as f:
                f.write(comp)
            logger.info(f"Comparison saved to {comp_path}")

        return all_metrics
