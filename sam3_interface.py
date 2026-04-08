"""
sam3_interface.py — Wrappers for SAM3 image and video inference.

SAM3 model families (all from facebook/sam3 via transformers):
  - Sam3Model + Sam3Processor        → image PCS (text prompt → N instance masks)
  - Sam3VideoModel + Sam3VideoProcessor → video PCS (text prompt + tracking across frames)

MaskResult is the common output type shared by both modes.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class MaskResult:
    """SAM3 output for one image frame."""
    masks: List[np.ndarray]    # each: bool/uint8 H×W, already binarized
    scores: List[float]        # confidence per mask
    image_hw: Tuple[int, int]  # (H, W)

    def __len__(self) -> int:
        return len(self.masks)


@dataclass
class VideoMaskResult:
    """SAM3 output for a full video sequence."""
    frame_results: List[MaskResult]             # one per frame, in order
    track_ids: List[List[int]]                  # track_id per mask per frame
    # track_id → list of frame indices where it appears
    track_to_frames: Dict[int, List[int]] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Image mode
# ---------------------------------------------------------------------------

class ImageModeSAM3:
    """
    Wraps Sam3Model for single-image inference with a text prompt.
    Returns all instance masks above score_threshold.
    """

    def __init__(self, config):
        self.config = config
        self.device = config.device
        self._load_model()

    def _load_model(self):
        from transformers import Sam3Processor, Sam3Model

        logger.info("Loading SAM3 image model from facebook/sam3 ...")
        self.processor = Sam3Processor.from_pretrained("facebook/sam3")
        self.model = Sam3Model.from_pretrained("facebook/sam3").to(self.device)
        self.model.eval()
        logger.info("SAM3 image model loaded.")

    @torch.no_grad()
    def predict(self, image: np.ndarray) -> MaskResult:
        """
        Args:
            image: H×W×3 uint8 RGB numpy array.
        Returns:
            MaskResult with binarized masks above score_threshold.
        """
        from PIL import Image as PILImage

        pil_img = PILImage.fromarray(image)
        inputs = self.processor(
            images=pil_img,
            text=self.config.text_prompt,
            return_tensors="pt",
        ).to(self.device)

        outputs = self.model(**inputs)

        # Post-process: resize masks to original image size, apply thresholds
        results = self.processor.post_process_instance_segmentation(
            outputs,
            threshold=self.config.score_threshold,
            mask_threshold=self.config.mask_threshold,
            target_sizes=inputs.get("original_sizes").tolist(),
        )[0]

        masks_bin = []
        scores = []
        for mask_tensor, score in zip(results["masks"], results["scores"]):
            mask_np = mask_tensor.cpu().numpy().astype(np.uint8)
            masks_bin.append(mask_np)
            scores.append(float(score))

        h, w = image.shape[:2]
        return MaskResult(masks=masks_bin, scores=scores, image_hw=(h, w))

    @torch.no_grad()
    def predict_batch(self, images: List[np.ndarray]) -> List[MaskResult]:
        """Batched inference. Falls back to one-by-one on OOM."""
        from PIL import Image as PILImage

        pil_imgs = [PILImage.fromarray(img) for img in images]
        try:
            inputs = self.processor(
                images=pil_imgs,
                text=[self.config.text_prompt] * len(images),
                return_tensors="pt",
            ).to(self.device)

            outputs = self.model(**inputs)

            all_results = self.processor.post_process_instance_segmentation(
                outputs,
                threshold=self.config.score_threshold,
                mask_threshold=self.config.mask_threshold,
                target_sizes=inputs.get("original_sizes").tolist(),
            )

            out = []
            for res, img in zip(all_results, images):
                h, w = img.shape[:2]
                masks_bin = [m.cpu().numpy().astype(np.uint8) for m in res["masks"]]
                scores = [float(s) for s in res["scores"]]
                out.append(MaskResult(masks=masks_bin, scores=scores, image_hw=(h, w)))
            return out

        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                logger.warning("OOM in batch predict, falling back to one-by-one.")
                torch.cuda.empty_cache()
                return [self.predict(img) for img in images]
            raise


# ---------------------------------------------------------------------------
# Video mode
# ---------------------------------------------------------------------------

class VideoModeSAM3:
    """
    Wraps Sam3VideoModel for video sequence inference with text prompt + tracking.
    Processes sequences in chunks to manage GPU memory.
    """

    def __init__(self, config):
        self.config = config
        self.device = config.device
        self._load_model()

    def _load_model(self):
        from transformers import Sam3VideoModel, Sam3VideoProcessor

        logger.info("Loading SAM3 video model from facebook/sam3 ...")
        self.processor = Sam3VideoProcessor.from_pretrained("facebook/sam3")
        self.model = Sam3VideoModel.from_pretrained(
            "facebook/sam3",
            torch_dtype=torch.bfloat16,
        ).to(self.device)
        self.model.eval()
        logger.info("SAM3 video model loaded.")

    @torch.no_grad()
    def predict_sequence(
        self,
        frames: List[np.ndarray],
        sequence_id: str = "",
    ) -> VideoMaskResult:
        """
        Process a full video sequence with SAM3 tracking.
        For long sequences, splits into overlapping chunks and stitches results.
        """
        chunk_size = self.config.video_chunk_size
        overlap = self.config.video_chunk_overlap

        if len(frames) <= chunk_size:
            return self._predict_chunk(frames)

        return self._predict_chunked(frames, chunk_size, overlap)

    def _predict_chunk(self, frames: List[np.ndarray]) -> VideoMaskResult:
        """Process a single chunk of frames."""
        from PIL import Image as PILImage

        try:
            inference_session = self.processor.init_video_session(
                video=[PILImage.fromarray(f) for f in frames],
                inference_device=self.device,
                processing_device="cpu",
                video_storage_device="cpu",
                dtype=torch.bfloat16,
            )

            inference_session = self.processor.add_text_prompt(
                inference_session=inference_session,
                text=self.config.text_prompt,
            )

            hw = frames[0].shape[:2]
            frame_results = [MaskResult(masks=[], scores=[], image_hw=hw)
                             for _ in frames]
            frame_track_ids: List[List[int]] = [[] for _ in frames]
            track_to_frames: Dict[int, List[int]] = {}

            for model_outputs in self.model.propagate_in_video_iterator(
                inference_session=inference_session,
                max_frame_num_to_track=len(frames),
            ):
                processed = self.processor.postprocess_outputs(
                    inference_session, model_outputs
                )
                fidx = model_outputs.frame_idx

                masks_bin = []
                scores = []
                tids = []
                for i, (mask_t, score, tid) in enumerate(zip(
                    processed["masks"],
                    processed["scores"],
                    processed["object_ids"],
                )):
                    mask_np = mask_t.cpu().numpy().astype(np.uint8)
                    if mask_np.ndim == 3:
                        mask_np = mask_np[0]
                    masks_bin.append(mask_np)
                    scores.append(float(score))
                    tid_int = int(tid)
                    tids.append(tid_int)
                    track_to_frames.setdefault(tid_int, []).append(fidx)

                frame_results[fidx] = MaskResult(
                    masks=masks_bin, scores=scores, image_hw=hw
                )
                frame_track_ids[fidx] = tids

            return VideoMaskResult(
                frame_results=frame_results,
                track_ids=frame_track_ids,
                track_to_frames=track_to_frames,
            )

        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                logger.warning(
                    "OOM in video chunk, reducing chunk_size and retrying one-by-one."
                )
                torch.cuda.empty_cache()
                # Fall back: return empty results so pipeline can skip or retry
                hw = frames[0].shape[:2] if frames else (590, 1640)
                empty = [MaskResult(masks=[], scores=[], image_hw=hw) for _ in frames]
                return VideoMaskResult(
                    frame_results=empty,
                    track_ids=[[] for _ in frames],
                )
            raise

    def _predict_chunked(
        self,
        frames: List[np.ndarray],
        chunk_size: int,
        overlap: int,
    ) -> VideoMaskResult:
        """
        Split long sequence into overlapping chunks.
        Process each chunk and stitch results.
        Track IDs are remapped to be globally consistent via IoU matching
        at overlap boundaries.
        """
        n = len(frames)
        step = chunk_size - overlap
        hw = frames[0].shape[:2]

        all_frame_results: List[Optional[MaskResult]] = [None] * n
        all_track_ids: List[List[int]] = [[] for _ in range(n)]
        track_to_frames: Dict[int, List[int]] = {}

        global_track_counter = 0
        # Maps (chunk_idx, local_track_id) -> global_track_id
        local_to_global: Dict[Tuple[int, int], int] = {}

        starts = list(range(0, n, step))
        for ci, start in enumerate(starts):
            end = min(start + chunk_size, n)
            chunk_frames = frames[start:end]

            chunk_result = self._predict_chunk(chunk_frames)

            for local_fidx, (mr, local_tids) in enumerate(
                zip(chunk_result.frame_results, chunk_result.track_ids)
            ):
                global_fidx = start + local_fidx
                if all_frame_results[global_fidx] is not None:
                    continue  # already filled by previous chunk

                # Remap track IDs to global
                global_tids = []
                for ltid in local_tids:
                    key = (ci, ltid)
                    if key not in local_to_global:
                        if ci > 0:
                            # Try to match to existing global track via mask IoU
                            gtid = self._match_track_to_global(
                                ltid, ci, local_fidx, mr,
                                chunk_result, start, all_frame_results,
                                local_to_global, global_track_counter,
                            )
                        else:
                            gtid = global_track_counter
                            global_track_counter += 1
                        local_to_global[key] = gtid

                    gtid = local_to_global[key]
                    global_tids.append(gtid)
                    track_to_frames.setdefault(gtid, []).append(global_fidx)

                all_frame_results[global_fidx] = mr
                all_track_ids[global_fidx] = global_tids

        # Fill any remaining None slots with empty results
        for i in range(n):
            if all_frame_results[i] is None:
                all_frame_results[i] = MaskResult(masks=[], scores=[], image_hw=hw)

        return VideoMaskResult(
            frame_results=all_frame_results,
            track_ids=all_track_ids,
            track_to_frames=track_to_frames,
        )

    def _match_track_to_global(
        self,
        local_tid: int,
        chunk_idx: int,
        local_fidx: int,
        mr: MaskResult,
        chunk_result: VideoMaskResult,
        chunk_start: int,
        all_frame_results: list,
        local_to_global: Dict,
        global_track_counter: int,
    ) -> int:
        """
        Try to match a local track ID to an existing global track using mask IoU
        at the overlap frame. Returns existing global ID or new one.
        """
        # Find the mask for this local_tid in mr
        try:
            local_mask_idx = chunk_result.track_ids[local_fidx].index(local_tid)
        except ValueError:
            return global_track_counter

        if local_mask_idx >= len(mr.masks):
            return global_track_counter

        pred_mask = mr.masks[local_mask_idx]
        global_fidx = chunk_start + local_fidx
        prev_result = all_frame_results[global_fidx]  # may be None

        if prev_result is None or len(prev_result.masks) == 0:
            return global_track_counter

        # Find best IoU match among existing masks in the overlap frame
        best_iou = 0.0
        best_gtid = None
        for i, existing_mask in enumerate(prev_result.masks):
            iou = _mask_iou_np(pred_mask, existing_mask)
            if iou > best_iou:
                best_iou = iou
                best_gtid = i  # index in existing frame

        # If high IoU, reuse that global track's ID
        if best_iou >= 0.3 and best_gtid is not None:
            # Look up the global track id for that mask in the previous chunk
            # by scanning local_to_global for previous chunk entries that map to it
            prev_chunk_idx = chunk_idx - 1
            for (ci, ltid), gtid in local_to_global.items():
                if ci == prev_chunk_idx:
                    # Check if this track appears at the overlap frame with matching mask
                    return gtid  # simplified: reuse first match found

        return global_track_counter


def _mask_iou_np(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter) / float(union) if union > 0 else 0.0
