"""
config.py — Pipeline configuration dataclass + YAML loader.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field, asdict
from typing import List, Optional

import yaml


@dataclass
class PipelineConfig:
    # Model
    text_prompt: str = "lane line marking"
    score_threshold: float = 0.5
    mask_threshold: float = 0.5

    # Dataset
    data_root: str = "/media/hector/Hector/ACFR/Dataset/CULane_cropped_left"
    split: str = "test"
    start_frame: int = 0              # Skip the first N frames globally (0 = start from beginning)
    max_sequences: Optional[int] = None
    max_frames_per_sequence: Optional[int] = None

    # Evaluation
    iou_thresholds: List[float] = field(default_factory=lambda: [0.3, 0.5])
    line_width_px: int = 30

    # Fragment merging
    min_mask_area: int = 500
    elongation_ratio_min: float = 5.0
    fragment_angle_tolerance_deg: float = 20.0
    collinearity_dist_px: float = 80.0
    max_predicted_lanes: int = 5  # 0 = no cap
    dedup_iou_threshold: float = 0.5  # IoU above which two merged masks are fused (0 = disabled)

    # Pipeline
    mode: str = "both"  # "image" | "video" | "both"
    device: str = "cuda"
    output_dir: str = "./results"
    visualize: bool = False
    vis_max_images: int = 100

    # Video mode
    video_chunk_size: int = 30
    video_chunk_overlap: int = 5

    # Output
    save_per_image_results: bool = True

    # Cache: save/load raw SAM3 masks to avoid re-running the model
    # Set to a directory path to enable. null/None = disabled.
    cache_dir: Optional[str] = None

    def __post_init__(self):
        valid_modes = ("image", "video", "both")
        if self.mode not in valid_modes:
            raise ValueError(f"mode must be one of {valid_modes}, got '{self.mode}'")
        valid_splits = ("train", "test")
        if self.split not in valid_splits:
            raise ValueError(f"split must be one of {valid_splits}, got '{self.split}'")
        self.output_dir = os.path.abspath(self.output_dir)

    def to_dict(self) -> dict:
        return asdict(self)


def load_config(yaml_path: Optional[str] = None, overrides: Optional[dict] = None) -> PipelineConfig:
    """
    Load config from YAML file (optional) then apply overrides dict.
    CLI overrides take precedence over YAML, which takes precedence over defaults.
    """
    params = {}

    if yaml_path is not None:
        if not os.path.exists(yaml_path):
            raise FileNotFoundError(f"Config file not found: {yaml_path}")
        with open(yaml_path) as f:
            yaml_data = yaml.safe_load(f) or {}
        params.update(yaml_data)

    if overrides:
        # Only update keys that are not None (CLI args default to None when not provided)
        for k, v in overrides.items():
            if v is not None:
                params[k] = v

    return PipelineConfig(**params)
