from __future__ import annotations

from statistics import median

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


class DetectionScore:
    """Kareler boyunca doğru, uydurma ve kaçırılan tespitleri sayar."""

    def __init__(self) -> None:
        self.tp = 0
        self.fp = 0
        self.fn = 0

    def update(self, n_predictions: int, n_truths: int, n_matches: int) -> None:

        self.tp += n_matches
        self.fp += n_predictions - n_matches
        self.fn += n_truths - n_matches

    @property
    def precision(self) -> float:

        total = self.fp + self.tp

        if total == 0:
            return 0.0

        return self.tp / total

    @property
    def recall(self) -> float:

        total = self.tp + self.fn
        if total == 0:
            return 0.0

        return self.tp / total


class DistanceError:
    """Tahmin edilen ve gerçek mesafeler arasındaki ortalama hata"""

    def __init__(self) -> None:
        self.count = 0
        self._absolute_sum = 0.0
        self._relative_sum = 0.0
        self._absolute_errors: list[float] = []

    def update(self, predicted: float, actual: float) -> None:

        abs_err = abs(predicted - actual)
        self._absolute_errors.append(abs_err)
        rel_err = abs_err / actual
        self.count += 1
        self._absolute_sum += abs_err
        self._relative_sum += rel_err

    @property
    def mae(self) -> float:

        if self.count == 0:
            return 0.0

        return self._absolute_sum / self.count

    @property
    def relative(self) -> float:
        if self.count == 0:
            return 0.0

        return self._relative_sum / self.count

    @property
    def median(self) -> float:

        if not self._absolute_errors:
            return 0.0

        return median(self._absolute_errors)
