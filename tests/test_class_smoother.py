from __future__ import annotations

import pytest

from dashcam_perception.smoothing import ClassSmoother
from dashcam_perception.tracker import Track

NAMES = {0: "person", 2: "car", 7: "truck"}


def make_track(track_id: int, class_id: int, confidence: float) -> Track:
    track = Track(
        track_id=track_id,
        xyxy=(0.0, 0.0, 10.0, 10.0),
        class_id=class_id,
        class_name=NAMES[class_id],
        confidence=confidence,
    )

    return track


def test_flipping_class_is_stabilized() -> None:
    smoother = ClassSmoother(NAMES, window=30)
    observations = [
        (7, 0.6),
        (7, 0.6),
        (2, 0.55),
        (7, 0.6),
        (2, 0.5),
    ]

    outputs: list[Track] = []
    for class_id, conf in observations:
        track = make_track(track_id=1, class_id=class_id, confidence=conf)
        updated = smoother.update([track])
        outputs.append(updated[0])

    assert [t.class_name for t in outputs] == ["truck"] * len(observations)


def test_ids_do_not_mix() -> None:
    smoother = ClassSmoother(NAMES)

    for _ in range(3):
        tracks = [
            make_track(track_id=1, class_id=2, confidence=0.8),
            make_track(track_id=2, class_id=7, confidence=0.85),
        ]
        updated = smoother.update(tracks)
        by_id = {t.track_id: t for t in updated}

        assert by_id[1].class_name == "car"
        assert by_id[2].class_name == "truck"


def test_history_expires_after_max_age() -> None:
    smoother = ClassSmoother(NAMES, max_age=2)

    smoother.update([make_track(track_id=1, class_id=7, confidence=0.95)])

    for _ in range(3):
        smoother.update([make_track(track_id=2, class_id=2, confidence=0.8)])

    updated = smoother.update([make_track(track_id=1, class_id=2, confidence=0.5)])
    by_id = {t.track_id: t for t in updated}

    assert by_id[1].class_id == 2
    assert by_id[1].class_name == "car"


def test_other_fields_are_preserved() -> None:
    smoother = ClassSmoother(NAMES)
    original = Track(
        track_id=42,
        xyxy=(12.0, 34.0, 120.0, 240.0),
        class_id=7,
        class_name=NAMES[7],
        confidence=0.73,
    )

    updated = smoother.update([original])

    assert len(updated) == 1
    result = updated[0]
    assert result.track_id == original.track_id
    assert result.xyxy == original.xyxy
    assert result.confidence == original.confidence
    assert result is not original


@pytest.mark.parametrize("window", [0, -1])
def test_window_below_one_is_rejected(window: int) -> None:
    with pytest.raises(ValueError, match="window"):
        ClassSmoother(NAMES, window=window)
