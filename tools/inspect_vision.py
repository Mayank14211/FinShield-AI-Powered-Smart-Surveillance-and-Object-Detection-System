"""Reproduce the visual acceptance sheet from procedural test targets only."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from finshield.fixtures import counter_clip, save_image
from finshield.vision.engine import Options, VisionSession
from finshield.vision.preprocessing import Frame, video_frames
from finshield.vision_targets import illustrated_face, objects

ACCENT = (87, 241, 179)


def panel(title: str, pixels: np.ndarray) -> np.ndarray:
    panel_image = np.full((298, 380, 3), (44, 32, 21), np.uint8)
    if pixels.ndim == 2:
        pixels = cv2.cvtColor(pixels, cv2.COLOR_GRAY2BGR)
    height, width = pixels.shape[:2]
    factor = min(360 / width, 246 / height)
    resized = cv2.resize(pixels, (round(width*factor), round(height*factor)),
                         interpolation=cv2.INTER_AREA)
    h, w = resized.shape[:2]
    x = (380 - w) // 2
    y = 42 + (246 - h) // 2
    panel_image[y:y+h, x:x+w] = resized
    cv2.putText(panel_image, title, (16, 29), 0, .57, (243, 240, 231), 1, cv2.LINE_AA)
    return panel_image


def sheet(session: VisionSession) -> np.ndarray:
    still = session.analyze(Frame("still", 0, 0, objects()), Options(features=True, segmentation=True))
    labeled = still.image.bgr.copy()
    for detection in still.objects:
        x, y, width, height = detection.box
        cv2.rectangle(labeled, (x, y, width, height), (56, 130, 14), 4)
        text = f"{detection.label} #{detection.track_id} {detection.score:.2f}"
        cv2.putText(labeled, text, (x, y-14), 0, .72, (42, 62, 32), 2, cv2.LINE_AA)
    target = session.analyze(Frame("face", 0, 0, illustrated_face()), Options(faces=True))
    drawing = target.image.bgr.copy()
    for box in target.faces:
        cv2.rectangle(drawing, box, (56, 130, 14), 3)
    points = still.image.bgr.copy()
    for x, y in still.features.points.astype(int):
        cv2.circle(points, (x, y), 3, (186, 18, 130), 2)

    with TemporaryDirectory() as folder:
        counter_clip(Path(folder))
        clip = video_frames(Path(folder) / "counter.avi", "counter")
        try:
            first = session.analyze(next(clip), Options(motion=True))
            second = session.analyze(next(clip), Options(motion=True))
        finally:
            clip.close()
    arrows = first.image.bgr.copy()
    for y in range(320, 425, 12):
        for x in range(8, 225, 16):
            dx, dy = second.motion.flow[y, x]
            if np.hypot(dx, dy) >= 2:
                cv2.arrowedLine(arrows, (x, y), (round(x+dx), round(y+dy)), ACCENT, 2, tipLength=.4)
    views = [
        panel("YOLOv5n detections and IDs", labeled),
        panel("Haar cascade on an illustration", drawing),
        panel(f"ORB keypoints ({len(still.features.points)})", points),
        panel("Contrast enhancement", still.image.enhanced),
        panel("Canny edges", still.segmentation.edges),
        panel("Otsu threshold", still.segmentation.threshold),
        panel("Filled foreground contours", still.segmentation.objects),
        panel("Background subtraction (card crop)", second.motion.foreground[295:445, :250]),
        panel("Optical flow (card crop)", arrows[295:445, :250]),
    ]
    return np.vstack([np.hstack(views[i:i+3]) for i in range(0, len(views), 3)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    destination = parser.parse_args().output
    destination.parent.mkdir(parents=True, exist_ok=True)
    with VisionSession() as demo:
        save_image(destination, sheet(demo))
