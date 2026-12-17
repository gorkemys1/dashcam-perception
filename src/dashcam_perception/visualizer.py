from __future__ import annotations

import cv2 as cv
import numpy as np

from dashcam_perception.detector import Detection
from dashcam_perception.tracker import Track


class Visualizer:
    """Tespit ve takip sonuçlarına kare çizer."""

    _PALETTE: list[tuple[int, int, int]] = [
        (255, 128, 0),
        (0, 220, 0),
        (0, 140, 255),
        (255, 0, 255),
        (0, 230, 250),
        (255, 200, 0),
        (128, 0, 255),
        (0, 80, 255),
    ]

    def __init__(self, color: tuple[int, int, int] = (0, 255, 0)) -> None:

        self.color = color

    def _draw_box(self, out, xyxy, label, color, scale) -> None:

        thickness = max(int(2 * scale), 1)
        font_scale = 0.6 * scale
        x1, y1, x2, y2 = map(int, xyxy)
        label_y = max(y1 - 6, 15)

        cv.rectangle(out, (x1, y1), (x2, y2), color, thickness)
        cv.putText(out, label, (x1, label_y), cv.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness)

    def draw_tracks(self, frame: np.ndarray, tracks: list[Track]) -> np.ndarray:

        out = frame.copy()
        scale = max(out.shape[0] / 720, 0.5)

        for track in tracks:
            color = self._PALETTE[track.track_id % len(self._PALETTE)]
            label = f"#{track.track_id} {track.class_name} {track.confidence:.2f}"
            self._draw_box(out, track.xyxy, label, color, scale)

        return out

    def draw_detections(self, frame: np.ndarray, detections: list[Detection]) -> np.ndarray:

        out = frame.copy()
        scale = max(out.shape[0] / 720, 0.5)

        for det in detections:
            label = f"{det.class_name} {det.confidence:.2f}"
            self._draw_box(out, det.xyxy, label, self.color, scale)

        return out
