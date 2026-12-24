from __future__ import annotations

from dataclasses import dataclass, field

from dashcam_perception.kitti import DONT_CARE, KittiObject
from dashcam_perception.matching import Box, match_boxes
from dashcam_perception.metrics import DetectionScore

COCO_VEHICLES = frozenset({"car", "bus", "truck"})
KITTI_VEHICLES = frozenset({"Car", "Van", "Truck"})
# Buradaki tahminler ne dogru ne yanlis sayilir: etiketsiz bolgeler ve COCO'da karsiligi
# belirsiz araclar (tramvay, romork).
KITTI_IGNORED = frozenset({DONT_CARE, "Tram", "Misc"})

DISTANCE_BINS = {"0-20 m": (0.0, 20.0), "20-40 m": (20.0, 40.0), "40+ m": (40.0, float("inf"))}

NEAR_DISTANCE = 20.0
VISIBILITY_GROUPS = ("tam gorunen", "kismen kapali", "cok kapali", "bilinmiyor", "kadraj disi")


def visibility_group(obj: KittiObject) -> str:
    """Aracın ne kadar göründüğü. Kadrajdan taşan araçlar kapanmasına bakılmadan ayrılır."""
    if obj.truncated > 0:
        return "kadraj disi"
    if obj.occluded in (0, 1, 2):
        return VISIBILITY_GROUPS[obj.occluded]
    return "bilinmiyor"


def covered_ratio(box: Box, region: Box) -> float:
    """Kutunun ne kadarının bölgenin içinde kaldığı (0.0 - 1.0).

    IoU'dan farkı: DontCare bölgesi kutudan çok büyük olabilir. IoU o zaman kutu tamamen
    içeride olsa bile küçük çıkar, bu oran ise 1.0 olur.
    """
    w = max(min(box[2], region[2]) - max(box[0], region[0]), 0.0)
    h = max(min(box[3], region[3]) - max(box[1], region[1]), 0.0)
    area = (box[2] - box[0]) * (box[3] - box[1])
    return w * h / area if area > 0 else 0.0


def find_ignored(
    predictions: list[Box],
    matched: set[int],
    objects: list[KittiObject],
    threshold: float = 0.5,
) -> set[int]:
    """Açıkta kalan ve etiketsiz bölgeye düşen tahminlerin indeksleri.

    Önce eşleştir, sonra ele: gerçek bir araçla eşleşen tahmin (matched) asla atılmaz.
    """
    regions = [o.xyxy for o in objects if o.type in KITTI_IGNORED]
    return {
        i
        for i, box in enumerate(predictions)
        if i not in matched and any(covered_ratio(box, r) >= threshold for r in regions)
    }


@dataclass
class VehicleEvaluator:
    """Araç tespitlerini KITTI etiketleriyle kare kare karşılaştırır."""

    iou_threshold: float = 0.5
    ignore_threshold: float = 0.5
    score: DetectionScore = field(default_factory=DetectionScore)
    by_distance: dict[str, DetectionScore] = field(
        default_factory=lambda: {name: DetectionScore() for name in DISTANCE_BINS}
    )
    near_by_visibility: dict[str, DetectionScore] = field(
        default_factory=lambda: {name: DetectionScore() for name in VISIBILITY_GROUPS}
    )

    def update(self, predictions: list[Box], objects: list[KittiObject]) -> None:
        truths = [o for o in objects if o.type in KITTI_VEHICLES]

        matches = match_boxes(predictions, [t.xyxy for t in truths], self.iou_threshold)
        matched_truths = {j for _, j in matches}

        ignored = find_ignored(predictions, {i for i, _ in matches}, objects, self.ignore_threshold)
        self.score.update(len(predictions) - len(ignored), len(truths), len(matches))

        # Uydurma kutunun gercek mesafesi yoktur; bu yuzden aralik bazinda yalniz recall anlamli.
        for name, (near, far) in DISTANCE_BINS.items():
            in_bin = {j for j, t in enumerate(truths) if near <= t.location[2] < far}
            n_found = len(in_bin & matched_truths)
            self.by_distance[name].update(n_found, len(in_bin), n_found)

        # Yakindaki araclari neden kaciriyoruz? Gorunurluge gore ayir.
        for j, t in enumerate(truths):
            if 0.0 <= t.location[2] < NEAR_DISTANCE:
                found = int(j in matched_truths)
                self.near_by_visibility[visibility_group(t)].update(found, 1, found)
