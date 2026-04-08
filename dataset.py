"""
dataset.py — CULane dataset loader.

Parses list/test.txt (or train.txt), loads .lines.txt labels,
and groups images into VideoSequence objects for video mode.

Label format (.lines.txt):
  Each line: "x1 y1 x2 y2 ..." space-separated pairs, bottom-to-top order.
  Line 0 of file = first detected lane, Line 1 = second detected lane.
  IMPORTANT: file line order does NOT encode left/right reliably.
  Left/right is assigned by x-centroid after parsing.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Iterator, List, Optional, Tuple

import numpy as np


IMG_W = 1640
IMG_H = 590
IMG_CENTER_X = IMG_W / 2  # 820.0


@dataclass
class LaneAnnotation:
    """Ground truth for one image frame."""
    image_path: str              # absolute path to .jpg
    label_path: str              # absolute path to .lines.txt
    left_lane: Optional[np.ndarray]   # shape (N, 2) float32 [x, y], or None
    right_lane: Optional[np.ndarray]  # shape (M, 2) float32 [x, y], or None
    sequence_id: str             # e.g. "driver_100_30frame/05250325_0272.MP4"
    frame_rel: str               # relative path from data_root, e.g. "/driver_.../00030.jpg"

    @property
    def has_left(self) -> bool:
        return self.left_lane is not None and len(self.left_lane) >= 2

    @property
    def has_right(self) -> bool:
        return self.right_lane is not None and len(self.right_lane) >= 2

    @property
    def num_gt_lanes(self) -> int:
        return int(self.has_left) + int(self.has_right)


@dataclass
class VideoSequence:
    sequence_id: str
    frames: List[LaneAnnotation] = field(default_factory=list)
    is_flat: bool = False        # True for driver_00_30frame (not a real video clip)


def parse_lines_txt(label_path: str) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Parse a .lines.txt file and return (left_lane, right_lane).
    Each is an (N, 2) float32 array of [x, y] pairs, or None if absent.
    Left/right is determined by x-centroid, not file line order.
    """
    if not os.path.exists(label_path):
        return None, None

    try:
        with open(label_path) as f:
            raw_lines = f.readlines()
    except OSError:
        return None, None

    lanes = []
    for line in raw_lines:
        tokens = line.strip().split()
        if len(tokens) < 4:  # need at least 2 points (4 numbers)
            continue
        try:
            coords = [float(t) for t in tokens]
        except ValueError:
            continue
        if len(coords) % 2 != 0:
            coords = coords[:-1]  # drop trailing orphan
        pts = np.array(coords, dtype=np.float32).reshape(-1, 2)
        if len(pts) >= 2:
            lanes.append(pts)

    return _assign_left_right(lanes)


def _assign_left_right(
    lanes: List[np.ndarray],
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Assign detected lanes to left/right by x-centroid.
    Returns (left_lane, right_lane).
    """
    if len(lanes) == 0:
        return None, None

    if len(lanes) == 1:
        cx = float(lanes[0][:, 0].mean())
        if cx < IMG_CENTER_X:
            return lanes[0], None
        else:
            return None, lanes[0]

    # Sort all lanes by x-centroid
    sorted_lanes = sorted(lanes, key=lambda pts: pts[:, 0].mean())

    if len(sorted_lanes) == 2:
        return sorted_lanes[0], sorted_lanes[1]

    # More than 2 lanes: take the one closest to center from the left side
    # and the one closest to center from the right side.
    left_candidates = [l for l in sorted_lanes if l[:, 0].mean() < IMG_CENTER_X]
    right_candidates = [l for l in sorted_lanes if l[:, 0].mean() >= IMG_CENTER_X]

    left_lane = left_candidates[-1] if left_candidates else None   # rightmost of left group
    right_lane = right_candidates[0] if right_candidates else None  # leftmost of right group

    return left_lane, right_lane


def _sequence_id_from_rel(rel_path: str) -> str:
    """
    Extract sequence_id from relative image path.
    Examples:
      /driver_00_30frame/00001.jpg           -> "driver_00_30frame"
      /driver_100_30frame/05250325_0272.MP4/00030.jpg -> "driver_100_30frame/05250325_0272.MP4"
    """
    # Strip leading slash and split
    parts = rel_path.lstrip("/").split("/")
    if len(parts) == 2:
        return parts[0]  # flat structure
    elif len(parts) >= 3:
        return "/".join(parts[:2])  # driver/sequence.MP4
    return parts[0]


class CULaneDataset:
    """
    Loads CULane dataset from a list file (test.txt or train.txt).
    Provides iteration over frames and grouping into VideoSequence objects.
    """

    def __init__(self, config):
        self.config = config
        self.data_root = config.data_root
        self.split = config.split
        self._annotations: List[LaneAnnotation] = []
        self._sequences: List[VideoSequence] = []
        self._load()

    def _load(self):
        list_path = os.path.join(self.data_root, "list", f"{self.split}.txt")
        if not os.path.exists(list_path):
            raise FileNotFoundError(f"List file not found: {list_path}")

        with open(list_path) as f:
            rel_paths = [l.strip() for l in f if l.strip()]

        annotations = []
        for rel in rel_paths:
            img_path = os.path.join(self.data_root, rel.lstrip("/"))
            # Label: same path but .lines.txt extension
            label_rel = os.path.splitext(rel)[0] + ".lines.txt"
            label_path = os.path.join(self.data_root, label_rel.lstrip("/"))

            left, right = parse_lines_txt(label_path)
            seq_id = _sequence_id_from_rel(rel)

            annotations.append(LaneAnnotation(
                image_path=img_path,
                label_path=label_path,
                left_lane=left,
                right_lane=right,
                sequence_id=seq_id,
                frame_rel=rel,
            ))

        self._annotations = annotations
        self._sequences = self._group_into_sequences(annotations)

    def _group_into_sequences(self, annotations: List[LaneAnnotation]) -> List[VideoSequence]:
        from collections import OrderedDict
        seq_map: dict = OrderedDict()
        for ann in annotations:
            sid = ann.sequence_id
            if sid not in seq_map:
                is_flat = sid == "driver_00_30frame" or "/" not in sid
                seq_map[sid] = VideoSequence(sequence_id=sid, is_flat=is_flat)
            seq_map[sid].frames.append(ann)

        sequences = list(seq_map.values())

        # Apply global start_frame: skip the first N frames across all sequences
        if getattr(self.config, "start_frame", 0) > 0:
            skip = self.config.start_frame
            for seq in sequences:
                if skip <= 0:
                    break
                if skip >= len(seq.frames):
                    skip -= len(seq.frames)
                    seq.frames = []
                else:
                    seq.frames = seq.frames[skip:]
                    skip = 0
            sequences = [s for s in sequences if s.frames]

        if self.config.max_sequences is not None:
            sequences = sequences[: self.config.max_sequences]

        if self.config.max_frames_per_sequence is not None:
            for seq in sequences:
                seq.frames = seq.frames[: self.config.max_frames_per_sequence]

        return sequences

    def get_sequences(self) -> List[VideoSequence]:
        return self._sequences

    def get_all_frames(self) -> Iterator[LaneAnnotation]:
        """Flat iterator over all frames across all sequences."""
        for seq in self._sequences:
            yield from seq.frames

    def __len__(self) -> int:
        return sum(len(s.frames) for s in self._sequences)

    def stats(self) -> dict:
        total = len(self)
        both = sum(1 for f in self.get_all_frames() if f.has_left and f.has_right)
        left_only = sum(1 for f in self.get_all_frames() if f.has_left and not f.has_right)
        right_only = sum(1 for f in self.get_all_frames() if not f.has_left and f.has_right)
        none_ = sum(1 for f in self.get_all_frames() if not f.has_left and not f.has_right)
        return {
            "total_frames": total,
            "total_sequences": len(self._sequences),
            "both_lanes": both,
            "left_only": left_only,
            "right_only": right_only,
            "no_lanes": none_,
        }
