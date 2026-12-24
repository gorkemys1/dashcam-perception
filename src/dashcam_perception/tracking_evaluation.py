from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from trackers.eval import (
    aggregate_clear_metrics,
    aggregate_identity_metrics,
    compute_clear_metrics,
    compute_identity_metrics,
)

from dashcam_perception.evaluation import KITTI_VEHICLES, find_ignored
from dashcam_perception.kitti import KittiObject
from dashcam_perception.matching import iou, match_boxes
from dashcam_perception.tracker import Track


@dataclass
class TrackingEvaluator:
    """Aynı aracın video boyunca aynı ID'yi koruyup korumadığını ölçer (IDF1, MOTA).

    Kareler update() ile toplanır. ID'ler yalnız bir sürüş içinde anlamlı olduğu için her
    sürüşün sonunda finish_sequence() çağrılmalıdır.
    """

    iou_threshold: float = 0.5
    _truth_ids: list[np.ndarray] = field(default_factory=list)
    _track_ids: list[np.ndarray] = field(default_factory=list)
    _similarities: list[np.ndarray] = field(default_factory=list)
    _identity: list[dict[str, Any]] = field(default_factory=list)
    _clear: list[dict[str, Any]] = field(default_factory=list)

    def update(self, tracks: list[Track], objects: list[KittiObject]) -> None:
        truths = [o for o in objects if o.type in KITTI_VEHICLES]
        boxes = [t.xyxy for t in tracks]

        matches = match_boxes(boxes, [t.xyxy for t in truths], self.iou_threshold)
        ignored = find_ignored(boxes, {i for i, _ in matches}, objects)
        kept = [t for i, t in enumerate(tracks) if i not in ignored]

        similarity = np.zeros((len(truths), len(kept)))
        for row, truth in enumerate(truths):
            for col, track in enumerate(kept):
                similarity[row, col] = iou(truth.xyxy, track.xyxy)

        self._truth_ids.append(np.array([t.track_id for t in truths], dtype=int))
        self._track_ids.append(np.array([t.track_id for t in kept], dtype=int))
        self._similarities.append(similarity)

    def finish_sequence(self) -> None:
        frames = (self._truth_ids, self._track_ids, self._similarities)
        self._identity.append(compute_identity_metrics(*frames, threshold=self.iou_threshold))
        self._clear.append(compute_clear_metrics(*frames, threshold=self.iou_threshold))
        self._truth_ids, self._track_ids, self._similarities = [], [], []

    def summary(self) -> dict[str, Any]:
        """Bütün sürüşlerin toplamı: önce sayılar toplanır, oranlar en son hesaplanır."""
        if self._truth_ids:
            raise RuntimeError("Son surus icin finish_sequence() cagrilmadi")
        return {
            **aggregate_identity_metrics(self._identity),
            **aggregate_clear_metrics(self._clear),
        }
