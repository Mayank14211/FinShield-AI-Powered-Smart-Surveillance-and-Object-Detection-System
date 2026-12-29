"""Generated object-only acceptance targets. Coordinates are in source pixels."""
import math

import cv2
import numpy as np


def illustrated_face() -> np.ndarray:
    frame = np.full((320, 320, 3), 245, np.uint8)
    dark = (38, 44, 62)
    skin = (168, 201, 247)
    cv2.ellipse(frame, (160, 155), (105, 130), 0, 0, 360, dark, -1)
    cv2.ellipse(frame, (160, 175), (96, 113), 0, 0, 360, skin, -1)
    for x in (120, 200):
        cv2.ellipse(frame, (x, 151), (23, 12), 0, 0, 360, (255, 255, 255), -1)
        cv2.circle(frame, (x, 151), 11, dark, -1)
        cv2.circle(frame, (x - 3, 148), 3, (255, 255, 255), -1)
        cv2.ellipse(frame, (x, 137), (24, 10), 0, 190, 350, dark, 5)
    cv2.ellipse(frame, (160, 189), (11, 6), 0, 0, 180, (90, 124, 170), 4)
    cv2.ellipse(frame, (160, 212), (35, 18), 0, 10, 170, (56, 62, 160), 5)
    return frame


def objects(offset: int = 0) -> np.ndarray:
    frame = np.full((480, 640, 3), (218, 222, 223), np.uint8)
    dark = (32, 38, 41)
    center = (155 + offset, 220)
    cv2.circle(frame, center, 112, dark, -1)
    cv2.circle(frame, center, 100, (250, 250, 250), -1)
    for hour in range(1, 13):
        angle = hour * math.pi / 6
        x = center[0] + int(79 * math.sin(angle))
        y = center[1] - int(79 * math.cos(angle))
        cv2.putText(frame, str(hour), (x - 6*len(str(hour)), y+6), 0, .57, dark, 2)
    for dx, dy in [(-38, -25), (59, -33), (0, 71)]:
        cv2.line(frame, center, (center[0]+dx, center[1]+dy), dark, 4)
    cv2.circle(frame, center, 7, dark, -1)

    cv2.rectangle(frame, (485, 229), (498, 479), (128, 128, 128), -1)
    for radius, color in [(110, (80, 80, 80)), (108, (255, 255, 255)), (102, (25, 30, 203))]:
        angles = (np.arange(8) + .5) * math.pi / 4
        points = np.column_stack((490 + radius*np.sin(angles), 200 + radius*np.cos(angles)))
        cv2.fillConvexPoly(frame, points.astype(np.int32), color)
    cv2.putText(frame, "STOP", (407, 223), 0, 2.1, (255, 255, 255), 6, cv2.LINE_AA)
    return frame
