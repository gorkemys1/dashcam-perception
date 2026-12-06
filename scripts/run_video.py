from __future__ import annotations

import time
from pathlib import Path

from dashcam_perception.detector import YoloDetector
from dashcam_perception.video import VideoWriter,VideoReader
from dashcam_perception.visualizer import Visualizer
from dashcam_perception.profiling import StageTimer

def main() -> None:
    input_path = Path("data/dashcam_sample.mp4")
    output_path = Path("outputs/dashcam_sample_out.mp4")

    detector = YoloDetector(weights="yolo11s.pt",imgsz=960)
    visualizer = Visualizer()

    timer = StageTimer()
    frame_idx = 0
    t_start = time.perf_counter()
    
    with (VideoReader(input_path) as reader,
          VideoWriter(output_path,reader.fps,reader.size) as writer,
          ):

        frames = iter(reader)

        while True:
            with timer.measure("read"): frame = next(frames,None)

            if frame is None:
                break

            with timer.measure("detect"): detections = detector.detect(frame)
            with timer.measure("draw"): annotated = visualizer.draw_detections(frame,detections)
            with timer.measure("write"): writer.write(annotated)

            frame_idx +=1
            if frame_idx % 30 == 0:
                print(f"{frame_idx} / {reader.frame_count} kare")
        

    wall_s = time.perf_counter() - t_start

    if frame_idx == 0:
        print("Hic kare islenmedi")
        return
    
    avg_wall_ms = (wall_s/ frame_idx) * 1000    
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
    

if __name__ == "__main__":
    main()