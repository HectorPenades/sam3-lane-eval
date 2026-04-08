#!/usr/bin/env python3
"""
run.py — Entry point for the SAM3 Lane Evaluation Pipeline.

Usage:
    python run.py                                    # use config.yaml defaults
    python run.py --config config.yaml               # explicit config file
    python run.py --mode image --max-sequences 5     # quick smoke test
    python run.py --prompt "road lane marking" --visualize
    python run.py --mode both --split test --output-dir ./my_results

CLI arguments override config.yaml values.
"""
import argparse
import logging
import sys
import os

# Allow running from any directory
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def parse_args():
    parser = argparse.ArgumentParser(
        description="SAM3 Lane Line Detection — Batch Evaluation Pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config", default=None,
        help="Path to YAML config file. Defaults to config.yaml in same directory.",
    )
    parser.add_argument(
        "--mode", choices=["image", "video", "both"], default=None,
        help="Evaluation mode: image, video, or both.",
    )
    parser.add_argument(
        "--prompt", default=None,
        help="Text prompt for SAM3 (e.g. 'lane line marking', 'road lane').",
    )
    parser.add_argument(
        "--split", choices=["train", "test"], default=None,
        help="Dataset split to evaluate.",
    )
    parser.add_argument(
        "--data-root", default=None,
        help="Path to CULane_cropped_left dataset root.",
    )
    parser.add_argument(
        "--output-dir", default=None,
        help="Directory to save results.",
    )
    parser.add_argument(
        "--start-frame", type=int, default=None,
        help="Skip the first N frames globally before starting evaluation.",
    )
    parser.add_argument(
        "--max-sequences", type=int, default=None,
        help="Limit number of sequences (useful for quick tests).",
    )
    parser.add_argument(
        "--max-frames", type=int, default=None,
        help="Limit frames per sequence.",
    )
    parser.add_argument(
        "--device", choices=["cuda", "cpu"], default=None,
        help="PyTorch device.",
    )
    parser.add_argument(
        "--visualize", action="store_true", default=None,
        help="Save overlay visualizations.",
    )
    parser.add_argument(
        "--iou-thresholds", nargs="+", type=float, default=None,
        help="IoU thresholds, e.g. --iou-thresholds 0.3 0.5",
    )
    parser.add_argument(
        "--line-width", type=int, default=None,
        help="GT polyline render thickness in pixels (default: 30).",
    )
    parser.add_argument(
        "--score-threshold", type=float, default=None,
        help="SAM3 minimum confidence score to keep a mask.",
    )
    parser.add_argument(
        "--min-mask-area", type=int, default=None,
        help="Minimum pixel area to keep a SAM3 mask fragment.",
    )
    parser.add_argument(
        "--cache-dir", default=None,
        help="Directory to save/load raw SAM3 masks (.npz per frame). "
             "On first run saves masks; subsequent runs skip SAM3 and load from cache.",
    )
    parser.add_argument(
        "--log-level", choices=["DEBUG", "INFO", "WARNING"], default="INFO",
        help="Logging verbosity.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # Configure logging
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
        datefmt="%H:%M:%S",
    )
    logger = logging.getLogger("run")

    # Resolve config file path
    script_dir = os.path.dirname(os.path.abspath(__file__))
    config_path = args.config
    if config_path is None:
        default_cfg = os.path.join(script_dir, "config.yaml")
        if os.path.exists(default_cfg):
            config_path = default_cfg
            logger.info(f"Using default config: {config_path}")
        else:
            logger.info("No config.yaml found, using dataclass defaults.")

    # Build overrides dict from CLI args (None values are ignored by load_config)
    overrides = {}
    if args.mode is not None:
        overrides["mode"] = args.mode
    if args.prompt is not None:
        overrides["text_prompt"] = args.prompt
    if args.split is not None:
        overrides["split"] = args.split
    if args.data_root is not None:
        overrides["data_root"] = args.data_root
    if args.output_dir is not None:
        overrides["output_dir"] = args.output_dir
    if args.start_frame is not None:
        overrides["start_frame"] = args.start_frame
    if args.max_sequences is not None:
        overrides["max_sequences"] = args.max_sequences
    if args.max_frames is not None:
        overrides["max_frames_per_sequence"] = args.max_frames
    if args.device is not None:
        overrides["device"] = args.device
    if args.visualize:
        overrides["visualize"] = True
    if args.iou_thresholds is not None:
        overrides["iou_thresholds"] = args.iou_thresholds
    if args.line_width is not None:
        overrides["line_width_px"] = args.line_width
    if args.score_threshold is not None:
        overrides["score_threshold"] = args.score_threshold
    if args.min_mask_area is not None:
        overrides["min_mask_area"] = args.min_mask_area
    if args.cache_dir is not None:
        overrides["cache_dir"] = args.cache_dir

    # Load config
    from config import load_config
    config = load_config(config_path, overrides)

    logger.info("Pipeline configuration:")
    for k, v in config.to_dict().items():
        logger.info(f"  {k}: {v}")

    # Run pipeline
    from pipeline import EvaluationPipeline
    pipeline = EvaluationPipeline(config)
    all_metrics = pipeline.run()

    # Print final summary
    print("\n" + "="*60)
    print("EVALUATION COMPLETE")
    print("="*60)
    for mode_name, metrics in all_metrics.items():
        print(metrics.summary_str())

    print(f"\nResults saved to: {config.output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
