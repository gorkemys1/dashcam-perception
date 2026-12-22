from __future__ import annotations

from dashcam_perception.detector import Detection
from dashcam_perception.tracker import ObjectTracker

NAMES = {2: "car", 7: "truck"}


def make_detection(x: float, class_id: int = 2, confidence: float = 0.9) -> Detection:
    return Detection(
        xyxy=(x, 100.0, x + 80.0, 180.0),
        class_id=class_id,
        class_name=NAMES[class_id],
        confidence=confidence,
    )


def test_moving_object_keeps_its_id() -> None:
    tracker = ObjectTracker(NAMES)

    ids: set[int] = set()
    for i in range(10):
        ids.update(t.track_id for t in tracker.update([make_detection(x=100.0 + 2 * i)]))

    assert len(ids) == 1


def test_two_objects_get_different_ids_and_names() -> None:
    tracker = ObjectTracker(NAMES)

    tracks = []
    for _ in range(5):
        tracks = tracker.update([make_detection(x=100.0), make_detection(x=600.0, class_id=7)])

    assert len({t.track_id for t in tracks}) == 2
    assert {t.class_name for t in tracks} == {"car", "truck"}


def test_low_confidence_detection_does_not_start_a_track() -> None:
    tracker = ObjectTracker(NAMES, track_activation_threshold=0.5)

    for _ in range(5):
        tracks = tracker.update([make_detection(x=100.0, confidence=0.3)])
        assert tracks == []


def test_id_survives_short_gap() -> None:
    tracker = ObjectTracker(NAMES)

    before = []
    for _ in range(5):
        before = tracker.update([make_detection(x=100.0)])

    for _ in range(3):
        assert tracker.update([]) == []

    after = tracker.update([make_detection(x=100.0)])

    assert [t.track_id for t in after] == [t.track_id for t in before]
