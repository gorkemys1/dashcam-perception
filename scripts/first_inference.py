from pathlib import Path

import cv2 as cv

from dashcam_perception.detector import YoloDetector


def main() -> None:

    img = cv.imread("data/street.jpg")
    if img is None:
        raise ValueError(f"Bulunamadi: {img}")

    dets = YoloDetector(weights="yolo11s.pt", imgsz=1280).detect(img)

    for det in dets:
        x1, y1, x2, y2 = det.xyxy
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        cv.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 6)
        cv.putText(
            img,
            f"{det.class_name} {det.confidence:.2f}",
            (x1, y1 - 10),
            cv.FONT_HERSHEY_SIMPLEX,
            1.5,
            (0, 0, 255),
            3,
        )

    Path("outputs").mkdir(exist_ok=True)
    cv.imwrite("outputs/street_out.jpg", img)


if __name__ == "__main__":
    main()
