from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DONT_CARE = "DontCare"


@dataclass(frozen=True)
class KittiObject:
    """KITTI etiket dosyasındaki tek satır: bir karedeki bir nesne."""

    frame: int
    track_id: int
    type: str
    truncated: int
    occluded: int
    xyxy: tuple[float, float, float, float]
    location: tuple[float, float, float]  # kamera ekseninde metre: x sag, y asagi, z ileri
    dimensions: tuple[float, float, float] = (0.0, 0.0, 0.0)  # metre: yukseklik, genislik, uzunluk
    rotation_y: float = 0.0  # radyan; 0 ise arac kameranin sagina bakiyor

    @property
    def is_dont_care(self) -> bool:
        """DontCare: etiketlenmemis bolge. Buradaki tahminler hata sayilmamali."""
        return self.type == DONT_CARE

    @property
    def nearest_z(self) -> float:
        """Aracın bize en yakın noktasının ileri mesafesi. location ise aracın ortasıdır."""
        _, width, length = self.dimensions
        half_depth = (
            abs(math.sin(self.rotation_y)) * length + abs(math.cos(self.rotation_y)) * width
        ) / 2
        return self.location[2] - half_depth


def load_labels(path: Path) -> dict[int, list[KittiObject]]:
    """Etiketleri kare numarasına göre gruplar. Nesnesiz kareler sözlükte yer almaz."""
    by_frame: dict[int, list[KittiObject]] = defaultdict(list)

    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue

        f = line.split()
        if len(f) != 17:
            raise ValueError(f"{path}: 17 alan bekleniyordu, {len(f)} bulundu: {line!r}")

        obj = KittiObject(
            frame=int(f[0]),
            track_id=int(f[1]),
            type=f[2],
            truncated=int(f[3]),
            occluded=int(f[4]),
            xyxy=(float(f[6]), float(f[7]), float(f[8]), float(f[9])),
            dimensions=(float(f[10]), float(f[11]), float(f[12])),
            location=(float(f[13]), float(f[14]), float(f[15])),
            rotation_y=float(f[16]),
        )
        by_frame[obj.frame].append(obj)

    return dict(by_frame)


def load_projection(path: Path) -> np.ndarray:
    """Sol renkli kameranın (image_02) 3x4 projeksiyon matrisini, yani P2'yi okur."""
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("P2:"):
            return np.array([float(v) for v in line.split()[1:]]).reshape(3, 4)

    raise ValueError(f"{path}: P2 satiri bulunamadi")


class KittiSequence:
    """Tek bir KITTI sürüşü: kareler, etiketler ve kamera kalibrasyonu."""

    def __init__(self, root: Path, name: str) -> None:
        self.name = name
        self.frames = sorted((root / "image_02" / name).glob("*.png"))
        if not self.frames:
            raise FileNotFoundError(f"Kare bulunamadi: {root / 'image_02' / name}")

        self._labels = load_labels(root / "label_02" / f"{name}.txt")
        self.projection = load_projection(root / "calib" / f"{name}.txt")

    def __len__(self) -> int:
        return len(self.frames)

    def objects(self, frame: int) -> list[KittiObject]:
        """Karedeki etiketler; nesne yoksa boş liste."""
        return self._labels.get(frame, [])
