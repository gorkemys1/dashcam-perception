from __future__ import annotations

import pytest

from dashcam_perception.metrics import CoverageMeter, DetectionScore, DistanceError, FlipCounter
from dashcam_perception.tracker import Track

NAMES = {2: "car", 7: "truck"}


def make_track(track_id: int, class_id: int) -> Track:
    return Track(
        track_id=track_id,
        xyxy=(0.0, 0.0, 10.0, 10.0),
        class_id=class_id,
        class_name=NAMES[class_id],
        confidence=0.8,
    )


def test_flip_counter_counts_each_class_change() -> None:
    counter = FlipCounter()

    for class_id in (2, 7, 7, 2):
        counter.update([make_track(track_id=1, class_id=class_id)])

    assert counter.total == 2


def test_flip_counter_keeps_ids_separate() -> None:
    counter = FlipCounter()

    for _ in range(3):
        counter.update([make_track(track_id=1, class_id=2), make_track(track_id=2, class_id=7)])

    assert counter.total == 0


def test_flip_counter_remembers_class_across_missing_frames() -> None:
    counter = FlipCounter()

    counter.update([make_track(track_id=1, class_id=2)])
    counter.update([])
    counter.update([make_track(track_id=1, class_id=7)])

    assert counter.total == 1


def test_coverage_accumulates_over_frames() -> None:
    meter = CoverageMeter()

    meter.update(n_detected=10, n_tracked=8)
    meter.update(n_detected=10, n_tracked=4)

    assert meter.ratio == pytest.approx(0.6)


def test_coverage_is_zero_without_detections() -> None:
    meter = CoverageMeter()

    meter.update(n_detected=0, n_tracked=0)

    assert meter.ratio == 0.0


def test_detection_score_counts_tp_fp_fn() -> None:
    score = DetectionScore()

    score.update(n_predictions=5, n_truths=4, n_matches=3)

    assert (score.tp, score.fp, score.fn) == (3, 2, 1)
    assert score.precision == pytest.approx(0.6)
    assert score.recall == pytest.approx(0.75)


def test_detection_score_accumulates_over_frames() -> None:
    score = DetectionScore()

    score.update(n_predictions=5, n_truths=4, n_matches=3)
    score.update(n_predictions=1, n_truths=2, n_matches=1)

    assert (score.tp, score.fp, score.fn) == (4, 2, 2)


def test_detection_score_is_zero_without_boxes() -> None:
    score = DetectionScore()

    score.update(n_predictions=0, n_truths=0, n_matches=0)

    assert score.precision == 0.0
    assert score.recall == 0.0


def test_distance_error_averages_absolute_and_relative() -> None:
    error = DistanceError()

    error.update(predicted=9.0, actual=10.0)
    error.update(predicted=44.0, actual=40.0)

    assert error.count == 2
    assert error.mae == pytest.approx(2.5)
    assert error.relative == pytest.approx(0.10)


def test_distance_error_is_zero_without_measurements() -> None:
    assert DistanceError().mae == 0.0
    assert DistanceError().relative == 0.0


def test_distance_error_divides_by_number_of_measurements() -> None:
    error = DistanceError()

    for _ in range(3):
        error.update(predicted=12.0, actual=10.0)

    assert error.mae == pytest.approx(2.0)
    assert error.relative == pytest.approx(0.20)


def test_median_is_not_affected_by_one_huge_error() -> None:
    error = DistanceError()

    for predicted in (12.0, 13.0, 13.0, 14.0, 7010.0):
        error.update(predicted=predicted, actual=10.0)

    assert error.median == pytest.approx(3.0)
    assert error.mae > 1000


def test_median_is_zero_without_measurements() -> None:
    assert DistanceError().median == 0.0
