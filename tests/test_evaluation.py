from __future__ import annotations

import pytest

from dashcam_perception.evaluation import VehicleEvaluator, covered_ratio, visibility_group
from dashcam_perception.kitti import KittiObject
from dashcam_perception.matching import Box

CAR_BOX = (0.0, 0.0, 10.0, 10.0)
FAR_AWAY = (500.0, 0.0, 510.0, 10.0)


def make_object(
    type_: str,
    xyxy: Box = CAR_BOX,
    distance: float = 10.0,
    occluded: int = 0,
    truncated: int = 0,
) -> KittiObject:
    return KittiObject(
        frame=0,
        track_id=1,
        type=type_,
        truncated=truncated,
        occluded=occluded,
        xyxy=xyxy,
        location=(0.0, 1.5, distance),
    )


def counts(evaluator: VehicleEvaluator) -> tuple[int, int, int]:
    return evaluator.score.tp, evaluator.score.fp, evaluator.score.fn


def test_match_false_positive_and_miss_are_counted() -> None:
    evaluator = VehicleEvaluator()

    evaluator.update([CAR_BOX, FAR_AWAY], [make_object("Car"), make_object("Van", (50, 0, 60, 10))])

    assert counts(evaluator) == (1, 1, 1)


@pytest.mark.parametrize("ignored_type", ["DontCare", "Tram", "Misc"])
def test_prediction_in_ignored_region_is_not_penalized(ignored_type: str) -> None:
    evaluator = VehicleEvaluator()

    evaluator.update([CAR_BOX], [make_object(ignored_type, (0, 0, 100, 100))])

    assert counts(evaluator) == (0, 0, 0)


def test_real_car_inside_ignored_region_still_counts() -> None:
    evaluator = VehicleEvaluator()

    evaluator.update([CAR_BOX], [make_object("DontCare", (0, 0, 100, 100)), make_object("Car")])

    assert counts(evaluator) == (1, 0, 0)


def test_vehicle_predicted_on_pedestrian_is_false_positive() -> None:
    evaluator = VehicleEvaluator()

    evaluator.update([CAR_BOX], [make_object("Pedestrian")])

    assert counts(evaluator) == (0, 1, 0)


def test_recall_is_split_by_distance() -> None:
    evaluator = VehicleEvaluator()

    evaluator.update([CAR_BOX], [make_object("Car"), make_object("Car", FAR_AWAY, distance=45.0)])

    assert evaluator.by_distance["0-20 m"].recall == 1.0
    assert evaluator.by_distance["40+ m"].recall == 0.0
    assert evaluator.by_distance["20-40 m"].fn == 0


def test_covered_ratio_ignores_region_size() -> None:
    assert covered_ratio(CAR_BOX, (0, 0, 1000, 1000)) == 1.0
    assert covered_ratio(CAR_BOX, (5, 0, 1000, 1000)) == pytest.approx(0.5)
    assert covered_ratio(CAR_BOX, FAR_AWAY) == 0.0


@pytest.mark.parametrize(
    ("occluded", "truncated", "expected"),
    [
        (0, 0, "tam gorunen"),
        (1, 0, "kismen kapali"),
        (2, 0, "cok kapali"),
        (3, 0, "bilinmiyor"),
        (0, 1, "kadraj disi"),
    ],
)
def test_visibility_group(occluded: int, truncated: int, expected: str) -> None:
    obj = make_object("Car", occluded=occluded, truncated=truncated)

    assert visibility_group(obj) == expected


def test_near_visibility_skips_far_vehicles() -> None:
    evaluator = VehicleEvaluator()

    evaluator.update(
        [CAR_BOX],
        [
            make_object("Car"),
            make_object("Car", (50, 0, 60, 10), occluded=2),
            make_object("Car", FAR_AWAY, distance=45.0, occluded=2),
        ],
    )

    assert evaluator.near_by_visibility["tam gorunen"].recall == 1.0
    assert evaluator.near_by_visibility["cok kapali"].fn == 1
