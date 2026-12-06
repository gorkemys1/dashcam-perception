from __future__ import annotations

import cv2 as cv
import numpy as np

from dashcam_perception.detector import Detection

class Visualizer:
    """Tespitleri kare üzerine çizer."""

    def __init__(self,color: tuple[int,int,int] = (0,255,0))-> None:

        self.color = color

    def draw_detections(self, frame: np.ndarray,detections: list[Detection]) -> np.ndarray:

        out = frame.copy()
        scale = max(out.shape[0] / 720, 0.5)
        thickness = max(int(2*scale),1)
        font_scale = 0.6*scale
        

        for det in detections:
            x1,y1,x2,y2 = map(int,det.xyxy)
            label_y = max(y1-6,15)
            cv.rectangle(out,(x1,y1),(x2,y2),self.color,thickness)
            cv.putText(out,f"{det.class_name} {det.confidence:.2f}",(x1,label_y),cv.FONT_HERSHEY_SIMPLEX,font_scale,self.color,thickness)

        return out