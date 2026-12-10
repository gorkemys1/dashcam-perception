from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import cv2 as cv
import numpy as np


class VideoReader:
    def __init__(self, path: str | Path) -> None:

        self.path = Path(path)

        if not self.path.exists():
            raise FileNotFoundError(f"Dosya bulunamadi! {self.path}")

        self.cap = cv.VideoCapture(str(self.path))

        if not self.cap.isOpened():
            raise RuntimeError(f"Video acilamadi! {self.path}")

    @property
    def fps(self) -> float:

        return self.cap.get(cv.CAP_PROP_FPS)

    @property
    def size(self) -> tuple[int, int]:

        width = int(self.cap.get(cv.CAP_PROP_FRAME_WIDTH))
        height = int(self.cap.get(cv.CAP_PROP_FRAME_HEIGHT))

        return width, height

    @property
    def frame_count(self) -> int:

        return int(self.cap.get(cv.CAP_PROP_FRAME_COUNT))

    def __iter__(self) -> Iterator[np.ndarray]:

        while True:
            ok, frame = self.cap.read()

            if not ok:
                break
            yield frame

    def release(self) -> None:
        self.cap.release()

    def __enter__(self) -> VideoReader:

        return self

    def __exit__(self, exc_type, exc, tb) -> None:

        self.release()


class VideoWriter:
    def __init__(self, path: str | Path, fps: float, size: tuple[int, int]) -> None:

        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv.VideoWriter_fourcc(*"mp4v")
        self.writer = cv.VideoWriter(str(path), fourcc, fps, size)

        if not self.writer.isOpened():
            raise RuntimeError(f"Video yazilamadi! {path}")

    def write(self, frame: np.ndarray) -> None:

        self.writer.write(frame)

    def release(self) -> None:
        self.writer.release()

    def __enter__(self) -> VideoWriter:

        return self

    def __exit__(self, exc_type, exc, tb) -> None:

        self.release()
