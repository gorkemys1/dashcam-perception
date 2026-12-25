from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from dashcam_perception.kitti import KittiObject, KittiSequence, load_labels, load_projection

CAR = "0 3 Car 0 1 -1.79 296.7 161.7 455.2 292.3 1.5 1.6 4.0 -4.5 1.8 13.4 -2.1"
DONT_CARE = "2 -1 DontCare -1 -1 -10 219.3 188.4 245.5 218.5 -1000 -1000 -1000 -10 -1 -1 -1"
P2 = "P2: 721.5 0 609.5 44.8 0 721.5 172.8 0.2 0 0 1 0.003"


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """Üç karelik sahte bir KITTI klasörü. 1. karede hiç nesne yok."""
    images = tmp_path / "image_02" / "0000"
    images.mkdir(parents=True)
    for i in (2, 0, 1):
        (images / f"{i:06d}.png").touch()

    (tmp_path / "label_02").mkdir()
    (tmp_path / "label_02" / "0000.txt").write_text(f"{CAR}\n{DONT_CARE}\n", encoding="utf-8")
    (tmp_path / "calib").mkdir()
    (tmp_path / "calib" / "0000.txt").write_text(f"P1: 1 2 3\n{P2}\n", encoding="utf-8")
    return tmp_path


def test_label_fields_are_parsed(root: Path) -> None:
    (car,) = load_labels(root / "label_02" / "0000.txt")[0]

    assert (car.track_id, car.type, car.occluded) == (3, "Car", 1)
    assert car.xyxy == (296.7, 161.7, 455.2, 292.3)
    assert car.location == (-4.5, 1.8, 13.4)
    assert not car.is_dont_care


def test_sequence_gives_sorted_frames_and_empty_list_without_objects(root: Path) -> None:
    sequence = KittiSequence(root, "0000")

    assert [p.stem for p in sequence.frames] == ["000000", "000001", "000002"]
    assert sequence.objects(1) == []
    assert sequence.objects(2)[0].is_dont_care


def test_projection_is_read_from_p2(root: Path) -> None:
    projection = load_projection(root / "calib" / "0000.txt")

    assert projection.shape == (3, 4)
    assert np.allclose(projection[0], [721.5, 0, 609.5, 44.8])


def test_broken_label_line_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "0000.txt"
    path.write_text("0 3 Car 0 1\n", encoding="utf-8")

    with pytest.raises(ValueError, match="17 alan"):
        load_labels(path)


def test_missing_sequence_is_reported(root: Path) -> None:
    with pytest.raises(FileNotFoundError):
        KittiSequence(root, "9999")


@pytest.mark.parametrize(
    ("rotation_y", "expected"),
    [
        (0.0, 19.0),  # yan duruyor: genisligin yarisi (1 m) one tasar
        (math.pi / 2, 18.0),  # bize arkasi/onu donuk: uzunlugun yarisi (2 m)
        (-math.pi / 2, 18.0),
    ],
)
def test_nearest_z_depends_on_orientation(rotation_y: float, expected: float) -> None:
    car = KittiObject(
        frame=0,
        track_id=0,
        type="Car",
        truncated=0,
        occluded=0,
        xyxy=(0.0, 0.0, 10.0, 10.0),
        location=(0.0, 1.5, 20.0),
        dimensions=(1.5, 2.0, 4.0),
        rotation_y=rotation_y,
    )

    assert car.nearest_z == pytest.approx(expected)
