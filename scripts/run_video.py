from __future__ import annotations

import time
from pathlib import Path

from dashcam_perception.detector import YoloDetector
from dashcam_perception.video import VideoWriter,VideoReader
from dashcam_perception.visualizer import Visualizer


def main() -> None:
    input_path = Path("data/dashcam_sample.mp4")
    output_path = Path("outputs/dashcam_sample_out.mp4")

    detector = YoloDetector(weights="yolo11s.pt",imgsz=960)
    visualizer = Visualizer()

    t_start = time.perf_counter()
    frame_idx = 0
    total_infer_s = 0.0
    with (VideoReader(input_path) as reader,
          VideoWriter(output_path,reader.fps,reader.size) as writer,
          ):
        
        for frame in reader:
            infer_t0 = time.perf_counter()
            detections = detector.detect(frame)
            total_infer_s += time.perf_counter() - infer_t0

            annotated = visualizer.draw_detections(frame,detections)
            writer.write(annotated)
            frame_idx +=1

            if frame_idx % 30 == 0:
                print(f"{frame_idx}/{reader.frame_count} kare")

    wall_s = time.perf_counter() - t_start

    if frame_idx >0 and wall_s >0:
        avg_wall_ms = (wall_s / frame_idx) *1000
        avg_infer_ms = (total_infer_s / frame_idx) * 1000
        real_fps = frame_idx / wall_s
    else:
        avg_wall_ms = 0.0
        avg_infer_ms = 0.0
        real_fps = 0.0

    print(
        f"Tamamlandi | Toplam kare: {frame_idx} | "
        f"Ort dongu: {avg_wall_ms:.2f} ms/kare | "
        f"Ort cikarim: {avg_infer_ms:.2f} ms/kare | "
        f"Ort FPS: {real_fps:.2f}"
    )

if __name__ == "__main__":
    main()