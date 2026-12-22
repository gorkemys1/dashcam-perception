from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from dashcam_perception import detector as detector_module
from dashcam_perception.detector import YoloDetector

FRAME = np.zeros((32, 32, 3), dtype=np.uint8)


class FakeBoxes:
    def __init__(self, rows: list[tuple[list[float], float, int]]) -> None:
        self.xyxy = torch.tensor([r[0] for r in rows])
        self.conf = torch.tensor([r[1] for r in rows])
        self.cls = torch.tensor([r[2] for r in rows])

    def __len__(self) -> int:
        return len(self.conf)


class FakeYOLO:
    """Ağırlık indirmeden YoloDetector'ı test etmek için sahte model."""

    names = {2: "car", 7: "truck"}

    def __init__(self, weights: str) -> None:
        self.rows: list[tuple[list[float], float, int]] = []
        self.kwargs: dict[str, Any] = {}

    def predict(self, frame: np.ndarray, **kwargs: Any) -> list[SimpleNamespace]:
        self.kwargs = kwargs
        return [SimpleNamespace(boxes=FakeBoxes(self.rows), names=self.names)]


@pytest.fixture(autouse=True)
def fake_yolo(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(detector_module, "YOLO", FakeYOLO)


def test_boxes_are_converted_to_detections() -> None:
    detector = YoloDetector()
    detector.model.rows = [([1.0, 2.0, 3.0, 4.0], 0.5, 7)]

    (det,) = detector.detect(FRAME)

    assert det.xyxy == (1.0, 2.0, 3.0, 4.0)
    assert (det.class_id, det.class_name, det.confidence) == (7, "truck", 0.5)


def test_no_boxes_gives_empty_list() -> None:
    assert YoloDetector().detect(FRAME) == []


def test_settings_are_passed_to_model() -> None:
    detector = YoloDetector(device="cpu", conf=0.4, imgsz=960)

    detector.detect(FRAME)

    assert detector.model.kwargs["device"] == "cpu"
    assert detector.model.kwargs["conf"] == 0.4
    assert detector.model.kwargs["imgsz"] == 960
    assert detector.model.kwargs["agnostic_nms"] is True
