from __future__ import annotations  
import csv
import statistics
import time
from dataclasses import dataclass,asdict,fields
from pathlib import Path

import cv2 as cv

from dashcam_perception.detector import YoloDetector


@dataclass(frozen=True)
class BenchmarkResult:
    weights: str
    imgsz: int
    num_detections: int
    median_ms: float
    mean_ms : float

def run_benchmark(image,weights:str, imgsz:int, warmup: int = 10, repeats: int = 30) -> BenchmarkResult:

    if repeats < 1:
        raise ValueError("repeats değeri en az 1 olmalıdır.")
    if warmup < 0:
        raise ValueError("warmup negatif olamaz.")
    
    detector = YoloDetector(weights=weights,imgsz=imgsz)
    times_ms: list[float] = []
    detections = []

    for _ in range(warmup):
        detector.detect(image)

    for _ in range(repeats):
        t0 = time.perf_counter()
        detections = detector.detect(image)
        ms = (time.perf_counter() - t0) * 1000
        times_ms.append(ms)

    num_detections = len(detections)
    mean_ms = round(sum(times_ms) / len(times_ms),2)
    median_ms = round(statistics.median(times_ms),2)

    print(
        f"{weights} @{imgsz}: {num_detections} tespit,"
        f"ort={mean_ms} ms, medyan={median_ms} ms"
    )

    return BenchmarkResult(
        weights=weights,
        imgsz=imgsz,
        num_detections = len(detections),
        mean_ms = mean_ms,
        median_ms=median_ms,
    )

def save_results(results: list[BenchmarkResult], path: Path) -> None:
    path.parent.mkdir(parents=True,exist_ok=True)

    fieldnames = [f.name for f in fields(BenchmarkResult)]

    with open(path,mode='w',encoding='utf-8',newline="") as file:

        writer = csv.DictWriter(file,fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(asdict(r) for r in results)



def main() -> None:
    image_path = Path("data/street.jpg")
    image = cv.imread(str(image_path))
    if image is None:
        raise ValueError(f"Görsel okunamadi {image_path}")

    configs = [
        ("yolo11n.pt",640),
        ("yolo11n.pt",1280),
        ("yolo11s.pt",640),
        ("yolo11s.pt",960),
        ("yolo11s.pt",1280),
        ("yolo11m.pt",960),
    ]

    results: list[BenchmarkResult] = []
    for weights, imgsz in configs:

        result = run_benchmark(image,weights,imgsz)
        results.append(result)

    save_results(results,Path("outputs/benchmark.csv"))


if __name__ == "__main__":
    main()
