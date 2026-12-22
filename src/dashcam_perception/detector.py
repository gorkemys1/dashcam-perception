from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from ultralytics import YOLO


@dataclass(frozen=True)
class Detection:
    xyxy: tuple[float, float, float, float]
    class_id: int
    class_name: str
    confidence: float


class YoloDetector:
    """YOLO ile tespit yapar. device=None ise GPU varsa GPU, yoksa CPU kullanilir."""

    def __init__(
        self,
        weights: str | Path = "yolo11s.pt",
        device: int | str | None = None,
        conf: float = 0.25,
        imgsz: int = 640,
    ) -> None:

        self.model = YOLO(weights)
        self.device = device
        self.conf = conf
        self.imgsz = imgsz

    def detect(self, frame: np.ndarray) -> list[Detection]:

        results = self.model.predict(
            frame,
            conf=self.conf,
            device=self.device,
            imgsz=self.imgsz,
            agnostic_nms=True,  # ayni nesneye farkli siniflardan cift kutu cikmasin
            verbose=False,
        )

        result = results[0]
        boxes = result.boxes
        names = result.names

        detections: list[Detection] = []

        if boxes is None or len(boxes) == 0:
            return detections

        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        cls_ids = boxes.cls.cpu().numpy()

        for box, confidence, cls_id in zip(xyxy, confs, cls_ids, strict=True):
            class_id = int(cls_id)
            bbox = tuple(float(v) for v in box)
            class_name = names[class_id]
            conf_value = float(confidence)
            detection = Detection(
                xyxy=bbox, class_id=class_id, class_name=class_name, confidence=conf_value
            )
            detections.append(detection)

        return detections

    @property
    def names(self) -> dict[int, str]:

        return self.model.names
