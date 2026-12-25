from __future__ import annotations

import argparse
from pathlib import Path

from dashcam_perception.distance import ground_distance
from dashcam_perception.evaluation import KITTI_VEHICLES
from dashcam_perception.kitti import load_labels, load_projection
from dashcam_perception.metrics import DistanceError

CAMERA_HEIGHT = 1.65  # KITTI kurulumunda kameranin yoldan yuksekligi (metre)
BIN_EDGES = (0.0, 10.0, 20.0, 30.0, 40.0, 60.0, float("inf"))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Mesafe formülünü KITTI'nin gerçek kutularıyla ölçer (YOLO kullanılmaz)."
    )
    parser.add_argument("--root", type=Path, default=Path("data/kitti/training"))
    args = parser.parse_args()

    bins = list(zip(BIN_EDGES[:-1], BIN_EDGES[1:], strict=True))
    errors = {b: DistanceError() for b in bins}
    impossible = dict.fromkeys(bins, 0)

    for label_path in sorted((args.root / "label_02").glob("*.txt")):
        projection = load_projection(args.root / "calib" / label_path.name)
        focal, horizon = projection[1, 1], projection[1, 2]

        for objects in load_labels(label_path).values():
            for obj in objects:
                # Kadrajdan tasan aracin alt kenari yola degdigi yer degil, resmin siniridir.
                if obj.type not in KITTI_VEHICLES or obj.truncated > 0 or obj.nearest_z <= 0:
                    continue

                actual = obj.nearest_z
                current = next(b for b in bins if b[0] <= actual < b[1])
                predicted = ground_distance(obj.xyxy[3], focal, horizon, CAMERA_HEIGHT)

                if predicted is None:
                    impossible[current] += 1
                else:
                    errors[current].update(predicted, actual)

    print(
        f"{'Mesafe (m)':<12}{'Arac':>8}{'MAE (m)':>10}{'Medyan (m)':>12}"
        f"{'Goreli':>9}{'Hesaplanamayan':>16}"
    )
    for (near, far), error in errors.items():
        name = f"{near:.0f}+" if far == float("inf") else f"{near:.0f}-{far:.0f}"
        print(
            f"{name:<12}{error.count:>8}{error.mae:>10.2f}{error.median:>12.2f}"
            f"{error.relative:>9.1%}{impossible[near, far]:>16}"
        )


if __name__ == "__main__":
    main()
