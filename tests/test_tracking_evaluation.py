from __future__ import annotations

import pytest

from dashcam_perception.kitti import KittiObject
from dashcam_perception.matching import Box
from dashcam_perception.tracker import Track
from dashcam_perception.tracking_evaluation import TrackingEvaluator

BOX = (0.0, 0.0, 10.0, 10.0)
OTHER_BOX = (100.0, 0.0, 110.0, 10.0)


def make_track(track_id: int, xyxy: Box = BOX) -> Track:
    return Track(track_id=track_id, xyxy=xyxy, class_id=2, class_name="car", confidence=0.9)


def make_object(track_id: int = 0, type_: str = "Car", xyxy: Box = BOX) -> KittiObject:
    return KittiObject(
        frame=0,
        track_id=track_id,
        type=type_,
        truncated=0,
        occluded=0,
        xyxy=xyxy,
        location=(0.0, 1.5, 10.0),
    )


def test_constant_id_is_perfect() -> None:
    evaluator = TrackingEvaluator()
    for _ in range(10):
        evaluator.update([make_track(7)], [make_object()])
    evaluator.finish_sequence()

    assert evaluator.summary()["IDF1"] == 1.0
    assert evaluator.summary()["IDSW"] == 0


def test_id_change_halfway_halves_idf1_but_not_recall() -> None:
    evaluator = TrackingEvaluator()
    for frame in range(100):
        evaluator.update([make_track(7 if frame < 50 else 12)], [make_object()])
    evaluator.finish_sequence()

    result = evaluator.summary()
    assert result["CLR_Re"] == 1.0
    assert result["IDF1"] == pytest.approx(0.5)
    assert result["IDSW"] == 1


def test_track_in_dont_care_region_is_not_penalized() -> None:
    evaluator = TrackingEvaluator()
    objects = [make_object(), make_object(-1, "DontCare", (90.0, 0.0, 200.0, 50.0))]
    evaluator.update([make_track(1), make_track(2, OTHER_BOX)], objects)
    evaluator.finish_sequence()

    assert evaluator.summary()["IDFP"] == 0


def test_same_id_in_different_sequences_is_not_an_id_switch() -> None:
    evaluator = TrackingEvaluator()
    for track_id in (1, 5):
        for _ in range(5):
            evaluator.update([make_track(track_id)], [make_object(track_id=0)])
        evaluator.finish_sequence()

    assert evaluator.summary()["IDF1"] == 1.0
    assert evaluator.summary()["IDSW"] == 0


def test_frames_without_vehicles_or_tracks_are_accepted() -> None:
    evaluator = TrackingEvaluator()
    evaluator.update([], [])
    evaluator.update([make_track(1)], [make_object()])
    evaluator.update([], [make_object()])
    evaluator.finish_sequence()

    assert evaluator.summary()["IDTP"] == 1
    assert evaluator.summary()["IDFN"] == 1


def test_unfinished_sequence_is_reported() -> None:
    evaluator = TrackingEvaluator()
    evaluator.update([make_track(1)], [make_object()])

    with pytest.raises(RuntimeError, match="finish_sequence"):
        evaluator.summary()
