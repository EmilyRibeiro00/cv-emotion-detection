"""
inference/visualizer.py
-----------------------
OpenCV drawing utilities for real-time emotion detection overlay.

Public API
----------
draw_bbox(frame, detection, color)          – rectangle around a face
overlay_label(frame, detection, label,
              confidence, color)            – emotion text above the box
annotate_face(frame, detection,
              emotion_label, confidence)    – bbox + label in one call
overlay_fps(frame, fps)                     – FPS counter in the corner
overlay_detection_count(frame, n)           – face-count badge
draw_probability_bars(frame, probs,
                      origin)              – mini per-class probability bars
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from data.dataset import DISPLAY_LABELS, NUM_CLASSES
from models.face_detector import FaceDetection

# ---------------------------------------------------------------------------
# Per-emotion color palette  (BGR — OpenCV convention)
# ---------------------------------------------------------------------------

# Each color is (B, G, R) uint8
EMOTION_COLORS: Dict[str, Tuple[int, int, int]] = {
    "neutral":  (180, 180, 180),   # light grey
    "happy":    ( 50, 205,  50),   # lime green
    "surprise": ( 50, 205, 255),   # gold-ish yellow
    "sad":      (255, 100,  50),   # muted blue
    "angry":    ( 40,  40, 220),   # red
    "disgust":  ( 40, 160,  40),   # dark green
    "fear":     (180,  50, 200),   # purple
}

_DEFAULT_COLOR: Tuple[int, int, int] = (200, 200, 200)

# Drawing constants
_BOX_THICKNESS: int = 2
_FONT = cv2.FONT_HERSHEY_DUPLEX
_FONT_SCALE_LABEL: float = 0.65
_FONT_SCALE_SMALL: float = 0.45
_FONT_THICKNESS: int = 1
_TEXT_PAD: int = 5          # pixels of padding around text background
_BAR_WIDTH: int = 100       # width of probability bar in pixels
_BAR_HEIGHT: int = 10       # height of each probability bar
_BAR_GAP: int = 3           # vertical gap between bars


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _emotion_color(label: str) -> Tuple[int, int, int]:
    """Return the BGR color for a given emotion label string."""
    return EMOTION_COLORS.get(label, _DEFAULT_COLOR)


def _put_text_with_background(
    frame: np.ndarray,
    text: str,
    origin: Tuple[int, int],
    font_scale: float,
    color: Tuple[int, int, int],
    bg_color: Tuple[int, int, int] = (0, 0, 0),
    alpha: float = 0.6,
) -> None:
    """Draw text with a semi-transparent filled-rectangle background.

    Args:
        frame: BGR uint8 frame (modified in-place).
        text: String to render.
        origin: ``(x, y)`` bottom-left corner of the text baseline.
        font_scale: OpenCV font scale factor.
        color: BGR text color.
        bg_color: BGR background fill color.
        alpha: Background opacity in ``[0, 1]``.
    """
    (tw, th), baseline = cv2.getTextSize(text, _FONT, font_scale, _FONT_THICKNESS)
    x, y = origin
    x1 = x - _TEXT_PAD
    y1 = y - th - _TEXT_PAD
    x2 = x + tw + _TEXT_PAD
    y2 = y + baseline + _TEXT_PAD

    # Clamp to frame
    h, w = frame.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)

    if x2 > x1 and y2 > y1:
        roi = frame[y1:y2, x1:x2]
        bg = np.full_like(roi, bg_color, dtype=np.uint8)
        cv2.addWeighted(bg, alpha, roi, 1 - alpha, 0, roi)
        frame[y1:y2, x1:x2] = roi

    cv2.putText(frame, text, (x, y), _FONT, font_scale, color, _FONT_THICKNESS, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# Public drawing functions
# ---------------------------------------------------------------------------

def draw_bbox(
    frame: np.ndarray,
    detection: FaceDetection,
    color: Optional[Tuple[int, int, int]] = None,
) -> None:
    """Draw a bounding box rectangle around a detected face.

    Modifies ``frame`` in-place.

    Args:
        frame: BGR uint8 frame.
        detection: ``FaceDetection`` with integer coordinates.
        color: BGR color; defaults to ``_DEFAULT_COLOR``.
    """
    c = color or _DEFAULT_COLOR
    cv2.rectangle(
        frame,
        (detection.x1, detection.y1),
        (detection.x2, detection.y2),
        c,
        _BOX_THICKNESS,
        lineType=cv2.LINE_AA,
    )

    # Corner accent lines for a more polished look
    corner_len = max(10, min(20, detection.width // 6))
    t = _BOX_THICKNESS + 1
    for px, py, dx, dy in [
        (detection.x1, detection.y1,  1,  1),
        (detection.x2, detection.y1, -1,  1),
        (detection.x1, detection.y2,  1, -1),
        (detection.x2, detection.y2, -1, -1),
    ]:
        cv2.line(frame, (px, py), (px + dx * corner_len, py), c, t, cv2.LINE_AA)
        cv2.line(frame, (px, py), (px, py + dy * corner_len), c, t, cv2.LINE_AA)


def overlay_label(
    frame: np.ndarray,
    detection: FaceDetection,
    emotion_label: str,
    confidence: float,
    color: Optional[Tuple[int, int, int]] = None,
) -> None:
    """Overlay the emotion label and confidence score above the bounding box.

    Modifies ``frame`` in-place.

    Args:
        frame: BGR uint8 frame.
        detection: ``FaceDetection`` used to position the text.
        emotion_label: Human-readable emotion string (e.g. ``"happy"``).
        confidence: Classifier confidence in ``[0, 1]``.
        color: BGR text color; defaults to the emotion's palette color.
    """
    c = color or _emotion_color(emotion_label)
    text = f"{emotion_label}  {confidence * 100:.1f}%"

    # Position: just above the top edge of the box
    x = detection.x1
    y = max(detection.y1 - _TEXT_PAD, 20)   # ensure text stays on screen

    _put_text_with_background(
        frame, text, (x, y),
        font_scale=_FONT_SCALE_LABEL,
        color=c,
        bg_color=(20, 20, 20),
        alpha=0.55,
    )


def annotate_face(
    frame: np.ndarray,
    detection: FaceDetection,
    emotion_label: str,
    confidence: float,
) -> None:
    """Draw bounding box and emotion label overlay in one call.

    Convenience wrapper that calls ``draw_bbox`` and ``overlay_label`` with
    the emotion-specific color from ``EMOTION_COLORS``.

    Modifies ``frame`` in-place.

    Args:
        frame: BGR uint8 frame.
        detection: Detected face bounding box.
        emotion_label: Predicted emotion string.
        confidence: Classifier confidence in ``[0, 1]``.
    """
    color = _emotion_color(emotion_label)
    draw_bbox(frame, detection, color=color)
    overlay_label(frame, detection, emotion_label, confidence, color=color)


def overlay_fps(
    frame: np.ndarray,
    fps: float,
    position: Tuple[int, int] = (10, 30),
) -> None:
    """Render an FPS counter in the top-left corner.

    Modifies ``frame`` in-place.

    Args:
        frame: BGR uint8 frame.
        fps: Current frames-per-second value.
        position: ``(x, y)`` pixel position for the text baseline.
    """
    text = f"FPS: {fps:.1f}"
    _put_text_with_background(
        frame, text, position,
        font_scale=_FONT_SCALE_LABEL,
        color=(50, 255, 50),
        bg_color=(0, 0, 0),
        alpha=0.5,
    )


def overlay_detection_count(
    frame: np.ndarray,
    n_faces: int,
    position: Optional[Tuple[int, int]] = None,
) -> None:
    """Render a face-count badge in the top-right area.

    Modifies ``frame`` in-place.

    Args:
        frame: BGR uint8 frame.
        n_faces: Number of detected faces.
        position: Override pixel position; defaults to top-right corner.
    """
    h, w = frame.shape[:2]
    text = f"Faces: {n_faces}"
    (tw, _), _ = cv2.getTextSize(text, _FONT, _FONT_SCALE_LABEL, _FONT_THICKNESS)
    pos = position or (w - tw - 15, 30)
    _put_text_with_background(
        frame, text, pos,
        font_scale=_FONT_SCALE_LABEL,
        color=(255, 220, 50),
        bg_color=(0, 0, 0),
        alpha=0.5,
    )


def draw_probability_bars(
    frame: np.ndarray,
    probs: np.ndarray,
    origin: Tuple[int, int],
    bar_width: int = _BAR_WIDTH,
    bar_height: int = _BAR_HEIGHT,
) -> None:
    """Draw a mini bar chart of per-class softmax probabilities near a face.

    Modifies ``frame`` in-place.

    Args:
        frame: BGR uint8 frame.
        probs: Float array of shape ``(7,)`` summing to approximately 1.
        origin: ``(x, y)`` pixel coordinate of the top-left corner of the chart.
        bar_width: Maximum bar pixel width (corresponds to probability 1.0).
        bar_height: Height in pixels of each individual bar.
    """
    frame_h, frame_w = frame.shape[:2]
    x0, y0 = origin

    for i, (label, prob) in enumerate(zip(DISPLAY_LABELS, probs)):
        y = y0 + i * (bar_height + _BAR_GAP)
        if y + bar_height > frame_h:
            break

        filled_w = int(prob * bar_width)
        color = _emotion_color(label)

        # Background track
        track_x2 = min(x0 + bar_width, frame_w)
        if track_x2 > x0:
            cv2.rectangle(frame, (x0, y), (track_x2, y + bar_height),
                          (60, 60, 60), -1)
        # Filled bar
        bar_x2 = min(x0 + filled_w, frame_w)
        if bar_x2 > x0:
            cv2.rectangle(frame, (x0, y), (bar_x2, y + bar_height),
                          color, -1)

        # Label text (to the right of the bar)
        label_x = min(x0 + bar_width + 4, frame_w - 30)
        label_text = f"{label[:3]} {prob * 100:.0f}%"
        cv2.putText(
            frame, label_text,
            (label_x, y + bar_height - 1),
            _FONT, _FONT_SCALE_SMALL,
            (220, 220, 220), 1, cv2.LINE_AA,
        )


def build_blank_frame(
    height: int = 480,
    width: int = 640,
    message: str = "No camera feed",
) -> np.ndarray:
    """Return a blank dark frame with a centred message.

    Useful as a placeholder when the webcam is unavailable.

    Args:
        height: Frame height in pixels.
        width: Frame width in pixels.
        message: Text to display.

    Returns:
        BGR uint8 numpy array.
    """
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    (tw, th), _ = cv2.getTextSize(message, _FONT, 0.8, 1)
    x = (width - tw) // 2
    y = (height + th) // 2
    cv2.putText(frame, message, (x, y), _FONT, 0.8, (160, 160, 160), 1, cv2.LINE_AA)
    return frame
