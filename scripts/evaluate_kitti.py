from __future__ import annotations

import argparse
from pathlib import Path

import cv2 as cv

from dashcam_perception.detector import YoloDetector
from dashcam_perception.evaluation import (
    COCO_VEHICLES,
    DISTANCE_BINS,
    NEAR_DISTANCE,
    VISIBILITY_GROUPS,
    VehicleEvaluator,
)
from dashcam_perception.kitti import KittiSequence
from dashcam_perception.tracker import ObjectTracker
from dashcam_perception.tracking_evaluation import TrackingEvaluator

KITTI_FPS = 10.0

# (track_activation_threshold, high_conf_det_threshold)
TRACKER_CONFIGS = {"Takip A (0.5/0.4)": (0.5, 0.4), "Takip B (0.7/0.6)": (0.7, 0.6)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tespit ve takibi KITTI etiketleriyle ölçer.")
    parser.add_argument("--root", type=Path, default=Path("data/kitti/training"))
    parser.add_argument(
        "--sequences", nargs="+", default=None, help="Örn. 0000 0004. Verilmezse hepsi."
    )
    parser.add_argument("--weights", type=str, default="yolo11s.pt")
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def print_table(evaluators: dict[str, VehicleEvaluator]) -> None:
    bins = "".join(f"{name:>10}" for name in DISTANCE_BINS)
    print(f"\n{'':<20}{'TP':>8}{'FP':>8}{'FN':>8}{'Prec.':>9}{'Recall':>9}  | Recall:{bins}")

    for name, ev in evaluators.items():
        s = ev.score
        by_bin = "".join(f"{ev.by_distance[b].recall:>10.1%}" for b in DISTANCE_BINS)
        print(
            f"{name:<20}{s.tp:>8}{s.fp:>8}{s.fn:>8}{s.precision:>9.1%}{s.recall:>9.1%}"
            f"  |        {by_bin}"
        )


def print_near_table(evaluators: dict[str, VehicleEvaluator]) -> None:
    print(f"\nYakin araclar (<{NEAR_DISTANCE:.0f} m), gorunurluge gore: bulunan / toplam (recall)")
    print(f"{'':<16}" + "".join(f"{name:>26}" for name in evaluators))

    for group in VISIBILITY_GROUPS:
        cells = ""
        for ev in evaluators.values():
            s = ev.near_by_visibility[group]
            cells += f"{f'{s.tp} / {s.tp + s.fn} ({s.recall:.1%})':>26}"
        print(f"{group:<16}{cells}")


def print_tracking_table(evaluators: dict[str, TrackingEvaluator]) -> None:
    print("\nKimlik takibi")
    print(
        f"{'':<20}{'IDF1':>8}{'IDP':>8}{'IDR':>8}{'MOTA':>8}{'ID degisimi':>13}{'Kopma':>8}"
        f"{'Cogu takipli / arac':>22}"
    )
    for name, ev in evaluators.items():
        m = ev.summary()
        vehicles = m["MT"] + m["PT"] + m["ML"]
        tracked = f"{m['MT']} / {vehicles}"
        print(
            f"{name:<20}{m['IDF1']:>8.1%}{m['IDP']:>8.1%}{m['IDR']:>8.1%}{m['MOTA']:>8.1%}"
            f"{m['IDSW']:>13}{m['Frag']:>8}{tracked:>22}"
        )


def main() -> None:
    args = parse_args()

    names = args.sequences or sorted(p.name for p in (args.root / "image_02").iterdir())
    detector = YoloDetector(
        weights=args.weights, device=args.device, imgsz=args.imgsz, conf=args.conf
    )
    evaluators = {name: VehicleEvaluator() for name in ("Yalniz YOLO", *TRACKER_CONFIGS)}
    tracking = {name: TrackingEvaluator() for name in TRACKER_CONFIGS}

    for name in names:
        sequence = KittiSequence(args.root, name)
        # Her surus ayri bir video: takipci sifirdan baslamali.
        trackers = {
            label: ObjectTracker(
                names=detector.names,
                frame_rate=KITTI_FPS,
                track_activation_threshold=activation,
                high_conf_det_threshold=high_conf,
            )
            for label, (activation, high_conf) in TRACKER_CONFIGS.items()
        }

        for i, path in enumerate(sequence.frames):
            frame = cv.imread(str(path))
            if frame is None:
                raise ValueError(f"Kare okunamadi: {path}")

            objects = sequence.objects(i)
            detections = detector.detect(frame)
            outputs = {"Yalniz YOLO": detections}
            outputs.update({label: t.update(detections) for label, t in trackers.items()})

            for label, items in outputs.items():
                vehicles = [x for x in items if x.class_name in COCO_VEHICLES]
                evaluators[label].update([v.xyxy for v in vehicles], objects)
                if label in tracking:
                    tracking[label].update(vehicles, objects)

        for evaluator in tracking.values():
            evaluator.finish_sequence()

        print(f"{name}: {len(sequence)} kare tamam", flush=True)

    print_table(evaluators)
    print_near_table(evaluators)
    print_tracking_table(tracking)


if __name__ == "__main__":
    main()
