"""Ultralytics YOLOv5n v7.0 exported with the standard 80 COCO classes."""
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .models import YOLO_PATH, YOLO_SHA256, verify

CLASSES = (
    "person,bicycle,car,motorcycle,airplane,bus,train,truck,boat,traffic light,fire hydrant,"
    "stop sign,parking meter,bench,bird,cat,dog,horse,sheep,cow,elephant,bear,zebra,giraffe,"
    "backpack,umbrella,handbag,tie,suitcase,frisbee,skis,snowboard,sports ball,kite,baseball bat,"
    "baseball glove,skateboard,surfboard,tennis racket,bottle,wine glass,cup,fork,knife,spoon,"
    "bowl,banana,apple,sandwich,orange,broccoli,carrot,hot dog,pizza,donut,cake,chair,couch,"
    "potted plant,bed,dining table,toilet,tv,laptop,mouse,remote,keyboard,cell phone,microwave,"
    "oven,toaster,sink,refrigerator,book,clock,vase,scissors,teddy bear,hair drier,toothbrush"
).split(",")


@dataclass(frozen=True)
class Detection:
    label: str
    score: float
    box: tuple[int, int, int, int]
    track_id: int | None = None


class ObjectDetector:
    def __init__(self, path: Path = YOLO_PATH, confidence: float = .35) -> None:
        if not 0 < confidence < 1:
            raise ValueError("Invalid confidence threshold")
        verify(path, YOLO_SHA256)
        self.model = cv2.dnn.readNetFromONNX(str(path))
        self.confidence = confidence

    def detect(self, bgr: np.ndarray) -> list[Detection]:
        h, w = bgr.shape[:2]
        scale = 640 / max(h, w)
        width, height = max(1, round(w*scale)), max(1, round(h*scale))
        left, top = (640-width)//2, (640-height)//2
        padded = np.full((640, 640, 3), 114, np.uint8)
        padded[top:top+height, left:left+width] = cv2.resize(bgr, (width, height))
        self.model.setInput(cv2.dnn.blobFromImage(padded, 1/255, swapRB=True))
        predictions = self.model.forward()[0]
        boxes, scores, ids = [], [], []
        for row in predictions[predictions[:, 4] >= self.confidence]:
            category = int(row[5:].argmax())
            score = float(row[4] * row[5 + category])
            if score < self.confidence:
                continue
            cx, cy, bw, bh = row[:4]
            x = max(0, round((cx - bw/2 - left) / scale))
            y = max(0, round((cy - bh/2 - top) / scale))
            right = min(w, round((cx + bw/2 - left) / scale))
            bottom = min(h, round((cy + bh/2 - top) / scale))
            if right > x and bottom > y:
                boxes.append((x, y, right-x, bottom-y))
                scores.append(score)
                ids.append(category)
        keep = cv2.dnn.NMSBoxesBatched(boxes, scores, ids, self.confidence, .45)
        return [Detection(CLASSES[ids[i]], scores[i], boxes[i]) for i in keep]
