from __future__ import annotations
from contextlib import ExitStack

import time
from pathlib import Path
import argparse

from dashcam_perception.detector import YoloDetector
from dashcam_perception.video import VideoWriter,VideoReader
from dashcam_perception.visualizer import Visualizer
from dashcam_perception.profiling import StageTimer

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Dashcam video üzerinde nesne tespiti",)
    parser.add_argument("--input",type=Path,required=True,help="Girdi videosunun yolu",)
    parser.add_argument("--weights",type=str,default="yolo11s.pt",help="Kullanılacak model ağırlık dosyası",)
    parser.add_argument("--imgsz",type=int,default=960,help="Çıkarım resim boyutu",)
    parser.add_argument("--conf",type=float,default=0.25,help="Güven eşik değeri",)
    parser.add_argument("--save-video",type=Path,default=None,help="Verilirse çıktı videosunun kaydedileceği yol.",)

    return parser.parse_args()



def main() -> None:
    args = parse_args()
    
    detector = YoloDetector(weights=args.weights,imgsz=args.imgsz,conf=args.conf)
    visualizer = Visualizer()

    timer = StageTimer()
    frame_idx = 0
    t_start = time.perf_counter()

    with ExitStack() as stack:
        reader = stack.enter_context(VideoReader(args.input))
        writer = None

        if args.save_video is not None:
            writer = stack.enter_context(VideoWriter(args.save_video,reader.fps,reader.size))

        frames = iter(reader)

        while True:
            with timer.measure("read"): frame = next(frames,None)

            if frame is None:
                break

            with timer.measure("detect"): detections = detector.detect(frame)

            if writer is not None:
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