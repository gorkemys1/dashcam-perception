from __future__ import annotations

import pytest

from dashcam_perception.distance import ground_distance


def test_kitti_van() -> None:
    distance = ground_distance(bottom=292.4, focal=721.5, horizon=172.9, camera_height=1.65)

    assert distance == pytest.approx(9.96, abs=0.01)


def test_lower_box_is_closer() -> None:
    near = ground_distance(bottom=300, focal=700, horizon=200, camera_height=1.5)
    far = ground_distance(bottom=250, focal=700, horizon=200, camera_height=1.5)

    assert near == pytest.approx(10.5)
    assert far == pytest.approx(21.0)


@pytest.mark.parametrize("bottom", [200, 150])
def test_box_at_or_above_horizon_has_no_distance(bottom: float) -> None:
    assert ground_distance(bottom=bottom, focal=700, horizon=200, camera_height=1.5) is None
