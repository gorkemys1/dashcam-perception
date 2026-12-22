from __future__ import annotations

from dashcam_perception.tracker import Track


class FlipCounter:
    """Aynı track_id'nin sınıfının kaç kez değiştiğini sayar."""

    def __init__(self) -> None:
        self.total = 0
        self._last_class: dict[int, int] = {}

    def update(self, tracks: list[Track]) -> None:

        for track in tracks:
            previous = self._last_class.get(track.track_id)

            if previous is not None and previous != track.class_id:
                self.total += 1

            self._last_class[track.track_id] = track.class_id


class CoverageMeter:
    """Takip edilen nesne sayısının tespit edilen nesne sayısına oranını ölçer."""

    def __init__(self) -> None:
        self.detected = 0
        self.tracked = 0

    def update(self, n_detected: int, n_tracked: int) -> None:
        self.detected += n_detected
        self.tracked += n_tracked

    @property
    def ratio(self) -> float:

        if self.detected == 0:
            return 0.0

        return self.tracked / self.detected
