from __future__ import annotations

import argparse
import time
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

from dashcam_perception.detector import YoloDetector
from dashcam_perception.metrics import CoverageMeter, FlipCounter
from dashcam_perception.profiling import StageTimer
from dashcam_perception.smoothing import ClassSmoother
from dashcam_perception.tracker import ObjectTracker, Track
from dashcam_perception.video import VideoReader, VideoWriter
from dashcam_perception.visualizer import Visualizer

SHORT_TRACK_FRAMES = 10


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Dashcam video üzerinde nesne tespiti",
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Girdi videosunun yolu",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default="yolo11s.pt",
        help="Kullanılacak model ağırlık dosyası",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=960,
        help="Çıkarım resim boyutu",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Güven eşik değeri",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Çalışma aygıtı: cpu, 0, 1... Verilmezse GPU varsa GPU, yoksa CPU.",
    )
    parser.add_argument(
        "--save-video",
        type=Path,
        default=None,
        help="Verilirse çıktı videosunun kaydedileceği yol.",
    )
    parser.add_argument(
        "--track",
        action="store_true",
        help="ByteTrack ile takibi aç",
    )
    parser.add_argument(
        "--track-activation",
        type=float,
        default=0.5,
        help="Yeni iz (track) başlatmak için gereken minimum güven eşiği.",
    )
    parser.add_argument(
        "--track-high-conf",
        type=float,
        default=0.4,
        help="Birincil eşleştirmede yüksek güvenli tespit sayılma eşiği.",
    )
    parser.add_argument(
        "--smooth",
        action="store_true",
        help="Sınıf etiketlerini iz boyunca yumuşat (--track gerektirir)",
    )
    parser.add_argument(
        "--smooth-window",
        type=int,
        default=30,
        help="Sınıf oylamasında kullanılacak kare sayısı.",
    )

    args = parser.parse_args()

    if args.smooth and not args.track:
        parser.error("--smooth için --track de gerekli")

    return args


def main() -> None:
    args = parse_args()

    detector = YoloDetector(
        weights=args.weights, device=args.device, imgsz=args.imgsz, conf=args.conf
    )
    visualizer = Visualizer()
    timer = StageTimer()
    tracker = None
    smoother = None

    raw_flips = FlipCounter()
    smooth_flips = FlipCounter()
    coverage = CoverageMeter()
    lifetimes: Counter[int] = Counter()
    frame_idx = 0
    t_start = time.perf_counter()

    with ExitStack() as stack:
        reader = stack.enter_context(VideoReader(args.input))
        writer = None

        if args.save_video is not None:
            writer = stack.enter_context(VideoWriter(args.save_video, reader.fps, reader.size))

        if args.track:
            tracker = ObjectTracker(
                names=detector.names,
                frame_rate=reader.fps or 25.0,
                track_activation_threshold=args.track_activation,
                high_conf_det_threshold=args.track_high_conf,
            )

        if args.smooth:
            smoother = ClassSmoother(names=detector.names, window=args.smooth_window)

        frames = iter(reader)

        while True:
            with timer.measure("read"):
                frame = next(frames, None)

            if frame is None:
                break

            with timer.measure("detect"):
                detections = detector.detect(frame)

            tracks: list[Track] = []
            if tracker is not None:
                with timer.measure("track"):
                    tracks = tracker.update(detections)
                lifetimes.update(t.track_id for t in tracks)
                coverage.update(len(detections), len(tracks))
                raw_flips.update(tracks)

                if smoother is not None:
                    with timer.measure("smooth"):
                        tracks = smoother.update(tracks)
                    smooth_flips.update(tracks)

            if writer is not None:
                with timer.measure("draw"):
                    if tracker is not None:
                        annotated = visualizer.draw_tracks(frame, tracks)

                    else:
                        annotated = visualizer.draw_detections(frame, detections)
                with timer.measure("write"):
                    writer.write(annotated)

            frame_idx += 1
            if frame_idx % 30 == 0:
                print(f"{frame_idx} / {reader.frame_count} kare")

    wall_s = time.perf_counter() - t_start

    if frame_idx == 0:
        print("Hic kare islenmedi")
        return

    avg_wall_ms = (wall_s / frame_idx) * 1000
    real_fps = frame_idx / wall_s

    print("\nAsama Sureleri (ms/kare):")
    stage_sum_ms = 0.0
    for name in timer.names():
        ms = timer.mean_ms(name)
        stage_sum_ms += ms
        print(f"   {name:<8} {ms:6.2f}")

    print(f"\nAsamalar Toplami: {stage_sum_ms:.2f} ms/kare")
    print(f"Duvar saati       :{avg_wall_ms:.2f} ms/kare")
    print(f"Fark              :{avg_wall_ms - stage_sum_ms:.2f} ms/kare")
    print(f"Toplam kare       :{frame_idx} | Ort FPS: {real_fps:.2f}")

    if tracker is not None:
        short_lived = sum(1 for count in lifetimes.values() if count < SHORT_TRACK_FRAMES)
        print(f"Toplam benzersiz ID: {len(lifetimes)}")
        print(f"Kisa omurlu ID (<{SHORT_TRACK_FRAMES} kare): {short_lived}")
        print(f"Kapsam (takip/tespit): {coverage.ratio:.1%}")
        print(f"Sinif degisimi (ham): {raw_flips.total}")
        if smoother is not None:
            print(f"Sinif degisimi (yumusatilmis): {smooth_flips.total}")


if __name__ == "__main__":
    main()
