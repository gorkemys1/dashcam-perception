from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import supervision as sv
from trackers import ByteTrackTracker

from dashcam_perception.detector import Detection


@dataclass(frozen=True)
class Track:
    track_id: int
    xyxy: tuple[float, float, float, float]
    class_id: int
    class_name: str
    confidence: float


class ObjectTracker:
    def __init__(
        self,
        names: dict[int, str],
        frame_rate: float = 25.0,
        track_activation_threshold: float = 0.5,
        high_conf_det_threshold: float = 0.4,
        lost_track_buffer: int = 30,
        minimum_consecutive_frames: int = 2,
    ) -> None:

        self._names = names
        self._tracker = ByteTrackTracker(
            frame_rate=frame_rate,
            track_activation_threshold=track_activation_threshold,
            minimum_consecutive_frames=minimum_consecutive_frames,
            high_conf_det_threshold=high_conf_det_threshold,
            lost_track_buffer=lost_track_buffer,
        )

    def update(self, detections: list[Detection]) -> list[Track]:

        if not detections:
            sv_detections = sv.Detections.empty()
        else:
            boxes = np.array([d.xyxy for d in detections], dtype=np.float32)
            confidences = np.array([d.confidence for d in detections], dtype=np.float32)
            class_ids = np.array([d.class_id for d in detections], dtype=int)

            sv_detections = sv.Detections(
                xyxy=boxes,
                confidence=confidences,
                class_id=class_ids,
            )
        tracked = self._tracker.update(sv_detections)
        if len(tracked) == 0:
            return []

        valid = tracked[tracked.tracker_id != -1]
        if len(valid) == 0:
            return []

        tracks: list[Track] = []

        for raw_box, raw_conf, raw_cls, raw_tid in zip(
            valid.xyxy, valid.confidence, valid.class_id, valid.tracker_id, strict=True
        ):
            box = tuple(float(v) for v in raw_box)
            confidence = float(raw_conf)
            track_id = int(raw_tid)
            class_id = int(raw_cls)
            class_name = self._names[class_id]

            track = Track(
                track_id=track_id,
                xyxy=box,
                class_id=class_id,
                class_name=class_name,
                confidence=confidence,
            )
            tracks.append(track)

        return tracks
