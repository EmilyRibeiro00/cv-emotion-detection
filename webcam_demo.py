"""
webcam_demo.py
--------------
Real-time emotion detection demo using a webcam or video file.

Usage
-----
# Default webcam, best checkpoint auto-detected:
    python webcam_demo.py

# Specify checkpoint explicitly:
    python webcam_demo.py --checkpoint checkpoints/best_fold0.pt

# Use a video file instead of webcam:
    python webcam_demo.py --source path/to/video.mp4

# Disable probability bar overlay:
    python webcam_demo.py --no-bars

# Save the annotated output to a file:
    python webcam_demo.py --save output.avi

Keyboard controls (while the window is open)
--------------------------------------------
    q / ESC   – quit
    s         – save a screenshot to disk
    p         – pause / resume
    b         – toggle probability bars
    f         – toggle FPS overlay
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("webcam_demo")


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Real-time emotion detection webcam demo."
    )
    parser.add_argument(
        "--config", type=str, default="config.yaml",
        help="Path to config YAML (default: config.yaml).",
    )
    parser.add_argument(
        "--checkpoint", type=str, default=None,
        help="Path to model checkpoint (.pt).  Auto-detected from config if omitted.",
    )
    parser.add_argument(
        "--source", type=str, default="0",
        help="Webcam index (0, 1, …) or path to a video file (default: 0).",
    )
    parser.add_argument(
        "--width", type=int, default=1280,
        help="Capture width in pixels (default: 1280).",
    )
    parser.add_argument(
        "--height", type=int, default=720,
        help="Capture height in pixels (default: 720).",
    )
    parser.add_argument(
        "--no-bars", action="store_true",
        help="Disable the per-class probability bars overlay.",
    )
    parser.add_argument(
        "--save", type=str, default=None,
        help="Save annotated video to this path (e.g. output.avi).",
    )
    parser.add_argument(
        "--window-name", type=str, default="Emotion Detection",
        help="OpenCV window title.",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Checkpoint auto-detection
# ---------------------------------------------------------------------------

def _find_best_checkpoint(cfg: dict) -> Path:
    """Scan the checkpoint directory for the best available fold checkpoint.

    Looks first in the backbone-specific subfolder (checkpoints/{backbone}/),
    then falls back to the root checkpoint dir for backwards compatibility.

    Args:
        cfg: Full config dict.

    Returns:
        Path to the located checkpoint.

    Raises:
        FileNotFoundError: If no checkpoint is found.
    """
    ckpt_dir = Path(cfg["paths"]["checkpoint_dir"])
    k_folds = int(cfg["training"]["k_folds"])
    backbone = cfg["model"].get("backbone", "efficientnet_b0")

    # Primary: backbone-specific subfolder created by the multi-model trainer
    backbone_dir = ckpt_dir / backbone
    for fold_idx in range(k_folds):
        p = backbone_dir / f"best_fold{fold_idx}.pt"
        if p.exists():
            return p

    # Fallback: root checkpoint dir (backwards compatibility with single-model runs)
    for fold_idx in range(k_folds):
        p = ckpt_dir / f"best_fold{fold_idx}.pt"
        if p.exists():
            return p

    # Last resort: any .pt file anywhere under the checkpoint dir
    pts = sorted(ckpt_dir.rglob("*.pt"))
    if pts:
        return pts[0]

    raise FileNotFoundError(
        f"No checkpoint found in '{ckpt_dir}'.  "
        "Run train.py first or pass --checkpoint explicitly."
    )


# ---------------------------------------------------------------------------
# Video writer helper
# ---------------------------------------------------------------------------

def _make_writer(
    path: str,
    fps: float,
    width: int,
    height: int,
) -> cv2.VideoWriter:
    """Create an OpenCV VideoWriter for saving annotated output.

    Args:
        path: Output file path.
        fps: Target frame rate.
        width: Frame width in pixels.
        height: Frame height in pixels.

    Returns:
        Opened ``cv2.VideoWriter``.
    """
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(path, fourcc, fps, (width, height))
    if not writer.isOpened():
        logger.warning("Failed to open VideoWriter for '%s'.", path)
    return writer


# ---------------------------------------------------------------------------
# Overlay helpers
# ---------------------------------------------------------------------------

def _draw_overlay(
    frame: np.ndarray,
    results: list,
    metrics,
    show_bars: bool,
    show_fps: bool,
) -> None:
    """Apply all visual overlays to the frame in-place.

    Args:
        frame: BGR uint8 frame.
        results: List of ``EmotionResult`` from the pipeline.
        metrics: ``FrameMetrics`` from the pipeline.
        show_bars: Whether to draw probability bars.
        show_fps: Whether to draw the FPS counter.
    """
    from inference.visualizer import (
        annotate_face,
        draw_probability_bars,
        overlay_detection_count,
        overlay_fps,
    )

    for result in results:
        annotate_face(
            frame,
            result.detection,
            result.emotion,
            result.confidence,
        )

        if show_bars:
            # Position bars to the right of the face box (or below if too close to edge)
            h, w = frame.shape[:2]
            bar_x = result.detection.x2 + 8
            bar_y = result.detection.y1

            # Flip to left side if bars would go off-screen
            bar_panel_w = 150   # rough width of bar + label text
            if bar_x + bar_panel_w > w:
                bar_x = max(0, result.detection.x1 - bar_panel_w - 8)

            draw_probability_bars(
                frame,
                result.probabilities,
                origin=(bar_x, bar_y),
            )

    if show_fps:
        overlay_fps(frame, metrics.fps)

    overlay_detection_count(frame, metrics.n_faces)

    # Latency info at the bottom-left
    lat_text = (
        f"det {metrics.detection_ms:.1f}ms  "
        f"cls {metrics.classification_ms:.1f}ms  "
        f"total {metrics.total_ms:.1f}ms"
    )
    h = frame.shape[0]
    cv2.putText(
        frame, lat_text, (10, h - 10),
        cv2.FONT_HERSHEY_DUPLEX, 0.42,
        (180, 180, 180), 1, cv2.LINE_AA,
    )


def _draw_paused_banner(frame: np.ndarray) -> None:
    """Draw a centred 'PAUSED' banner on the frame in-place."""
    h, w = frame.shape[:2]
    text = "PAUSED  (press P to resume)"
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, 1.0, 2)
    x = (w - tw) // 2
    y = (h + th) // 2
    # Dark background strip
    cv2.rectangle(frame, (0, y - th - 15), (w, y + 15), (30, 30, 30), -1)
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_DUPLEX,
                1.0, (50, 255, 255), 2, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# Main demo loop
# ---------------------------------------------------------------------------

def run_demo(args: argparse.Namespace) -> None:
    """Main demo loop: open capture → process → display → handle keys.

    Args:
        args: Parsed CLI arguments.
    """
    # --- Config ---
    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    # --- Checkpoint ---
    ckpt_path = args.checkpoint or _find_best_checkpoint(cfg)
    logger.info("Using checkpoint: %s", ckpt_path)

    # --- Build pipeline ---
    from inference.pipeline import build_pipeline
    logger.info("Building EmotionPipeline …")
    pipeline = build_pipeline(cfg, checkpoint_path=ckpt_path)
    logger.info("Warming up pipeline …")
    pipeline.warmup(n_iterations=3)
    logger.info("Pipeline ready.  %r", pipeline)

    # --- Open capture ---
    source: int | str
    try:
        source = int(args.source)
    except ValueError:
        source = args.source

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        logger.error("Cannot open capture source '%s'.", args.source)
        from inference.visualizer import build_blank_frame
        blank = build_blank_frame(message=f"Cannot open: {args.source}")
        cv2.imshow(args.window_name, blank)
        cv2.waitKey(3000)
        cv2.destroyAllWindows()
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    logger.info("Capture resolution: %d × %d", actual_w, actual_h)

    target_fps = float(cfg["inference"].get("target_fps", 30))
    frame_delay_ms = max(1, int(1000 / target_fps))

    # --- VideoWriter ---
    writer: cv2.VideoWriter | None = None
    if args.save:
        writer = _make_writer(args.save, target_fps, actual_w, actual_h)
        logger.info("Saving output to '%s'.", args.save)

    # --- State flags ---
    show_bars = not args.no_bars
    show_fps = True
    paused = False
    screenshot_idx = 0
    last_frame: np.ndarray | None = None

    logger.info(
        "Demo running.  Keys: Q/ESC=quit  S=screenshot  P=pause  B=bars  F=fps"
    )
    cv2.namedWindow(args.window_name, cv2.WINDOW_NORMAL)

    # --- Main loop ---
    while True:
        if not paused:
            ret, frame = cap.read()
            if not ret:
                if isinstance(source, str):
                    # Video file ended — loop back
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                logger.warning("Frame capture failed.")
                break

            results, metrics = pipeline.process_frame(frame)
            _draw_overlay(frame, results, metrics, show_bars, show_fps)
            last_frame = frame.copy()
        else:
            # Show last frame with paused banner
            frame = last_frame.copy() if last_frame is not None else np.zeros(
                (actual_h, actual_w, 3), dtype=np.uint8
            )
            _draw_paused_banner(frame)

        cv2.imshow(args.window_name, frame)

        if writer is not None and not paused:
            writer.write(frame)

        # --- Key handling ---
        key = cv2.waitKey(frame_delay_ms) & 0xFF

        if key in (ord("q"), 27):            # Q or ESC
            logger.info("Quit requested.")
            break
        elif key == ord("s"):                # Screenshot
            screenshot_idx += 1
            fname = f"screenshot_{screenshot_idx:04d}.png"
            cv2.imwrite(fname, frame)
            logger.info("Screenshot saved: %s", fname)
        elif key == ord("p"):                # Pause toggle
            paused = not paused
            logger.info("Paused: %s", paused)
        elif key == ord("b"):                # Bars toggle
            show_bars = not show_bars
            logger.info("Probability bars: %s", show_bars)
        elif key == ord("f"):                # FPS toggle
            show_fps = not show_fps
            logger.info("FPS overlay: %s", show_fps)

    # --- Cleanup ---
    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()
    logger.info("Demo closed.")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    args = _parse_args()
    run_demo(args)
