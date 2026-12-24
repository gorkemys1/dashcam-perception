from __future__ import annotations

import pytest

from dashcam_perception.matching import iou, match_boxes


def test_identical_boxes_have_iou_one() -> None:
    assert iou((10, 10, 20, 20), (10, 10, 20, 20)) == pytest.approx(1.0)


def test_partial_overlap() -> None:
    # Kesisim 5x10 = 50, birlesim 100 + 100 - 50 = 150
    assert iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(1 / 3)


@pytest.mark.parametrize(
    "other",
    [
        (20, 0, 30, 10),  # sadece yatayda ayrik
        (20, 20, 30, 30),  # iki eksende de ayrik
        (10, 0, 20, 10),  # kenarlari degiyor
    ],
)
def test_boxes_without_overlap_have_iou_zero(other: tuple[float, float, float, float]) -> None:
    assert iou((0, 0, 10, 10), other) == 0.0


def test_zero_area_boxes_do_not_crash() -> None:
    assert iou((5, 5, 5, 5), (5, 5, 5, 5)) == 0.0


def test_best_pair_wins_regardless_of_order() -> None:
    truth = [(0, 0, 10, 10)]
    predictions = [(0, 0, 10, 7), (0, 0, 10, 9)]  # IoU 0.7 ve 0.9

    assert match_boxes(predictions, truth) == [(1, 0)]


def test_each_box_is_used_once() -> None:
    truth = [(0, 0, 10, 10), (100, 0, 110, 10)]
    predictions = [(100, 0, 110, 10), (0, 0, 10, 10), (0, 0, 10, 9)]

    assert sorted(match_boxes(predictions, truth)) == [(0, 1), (1, 0)]


def test_threshold_is_inclusive() -> None:
    truth = [(0, 0, 10, 10)]

    assert match_boxes([(0, 0, 10, 5)], truth, iou_threshold=0.5) == [(0, 0)]
    assert match_boxes([(0, 0, 10, 4)], truth, iou_threshold=0.5) == []


def test_empty_inputs() -> None:
    assert match_boxes([], [(0, 0, 10, 10)]) == []
    assert match_boxes([(0, 0, 10, 10)], []) == []
