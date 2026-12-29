"""Render a selected vision layer while preserving object identities."""
import base64

import cv2
import numpy as np

from finshield.vision.engine import Analysis
from finshield.vision.faces import FaceDetector
from finshield.vision.features import describe
from finshield.vision.segmentation import segment

VIEWS = ("Tracking", "Grayscale", "Enhanced", "Edges", "Threshold", "Segmentation",
         "HOG", "ORB", "Haar faces", "Foreground", "Optical flow")


def jpeg(image: np.ndarray) -> str:
    ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise ValueError("Could not encode the selected view")
    return base64.b64encode(data).decode("ascii")


def _hog(values: np.ndarray) -> np.ndarray:
    # Default OpenCV HOG orders the 7 x 15 blocks column first, with four cells each.
    bins = values.reshape(7, 15, 4, 9).mean(axis=2)
    canvas = np.zeros((480, 224), np.uint8)
    for x, y, index in np.ndindex(bins.shape):
        angle = np.pi * (index + .5) / 9
        dx, dy = round(14 * np.cos(angle)), round(14 * np.sin(angle))
        cx, cy = 16 + 32*x, 16 + 32*y
        patch = np.zeros((32, 32), np.uint8)
        cv2.line(patch, (16-dx, 16-dy), (16+dx, 16+dy), int(255*bins[x, y, index]), 2)
        block = canvas[cy-16:cy+16, cx-16:cx+16]
        np.maximum(block, patch, out=block)
    return canvas


def render(result: Analysis, mode: str) -> tuple[str, str]:
    image = result.image
    pixels = image.bgr.copy()
    note = ""
    if mode == "Grayscale":
        pixels = image.gray
    elif mode == "Enhanced":
        pixels = image.enhanced
    elif mode in {"Edges", "Threshold", "Segmentation"}:
        mask = segment(image.gray)
        pixels = {"Edges": mask.edges, "Threshold": mask.threshold, "Segmentation": mask.objects}[mode]
    elif mode == "Haar faces":
        faces = FaceDetector().detect(image.gray)
        for box in faces:
            cv2.rectangle(pixels, box, (80, 206, 224), 2)
        note = f"{len(faces)} face regions"
    elif mode in {"HOG", "ORB"}:
        features = describe(image.gray)
        if mode == "ORB":
            for x, y in features.points.astype(int):
                cv2.circle(pixels, (x, y), 3, (186, 18, 130), 2)
            note = f"{len(features.points)} keypoints"
        else:
            pixels = _hog(features.hog)
            note = f"{len(features.hog):,} gradient features"
    elif mode in {"Foreground", "Optical flow"}:
        if result.motion is None:
            note = "Select a clip or camera for motion"
        elif mode == "Foreground":
            pixels = result.motion.foreground
        else:
            flow = result.motion.flow
            for y in range(8, flow.shape[0], 16):
                for x in range(8, flow.shape[1], 16):
                    dx, dy = flow[y, x]
                    if dx*dx + dy*dy > 2:
                        cv2.arrowedLine(pixels, (x, y), (round(x+dx), round(y+dy)), (80, 230, 130), 2)
    if pixels.ndim == 2:
        pixels = cv2.cvtColor(pixels, cv2.COLOR_GRAY2BGR)
    if mode != "HOG":
        for obj in result.objects:
            x, y, w, h = obj.box
            cv2.rectangle(pixels, obj.box, (97, 230, 190), 2)
            text = f"{obj.label} #{obj.track_id}  {obj.score:.0%}"
            length = cv2.getTextSize(text, 0, .5, 1)[0][0] + 10
            left = max(0, min(x, pixels.shape[1]-length))
            top = max(0, y-22)
            cv2.rectangle(pixels, (left, top), (left+length, top+22), (97, 230, 190), -1)
            cv2.putText(pixels, text, (left+4, top+16), 0, .5, (32, 31, 19), 1, cv2.LINE_AA)
    return jpeg(pixels), note
