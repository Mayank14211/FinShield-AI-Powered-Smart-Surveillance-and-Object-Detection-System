"""Class-aware greedy matching with short-lived tracks for a controlled counter."""
from dataclasses import replace

from .detection import Detection


def overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    x, y, w, h = a
    u, v, width, height = b
    dx = max(0, min(x+w, u+width) - max(x, u))
    dy = max(0, min(y+h, v+height) - max(y, v))
    intersection = dx * dy
    return intersection / (w*h + width*height - intersection)


class Tracker:
    def __init__(self, max_missed: int = 2) -> None:
        self.max_missed = max_missed
        self._tracks: dict[int, tuple[Detection, int]] = {}
        self._next_id = 1

    def update(self, detections: list[Detection], number: int) -> list[Detection]:
        self._tracks = {key: pair for key, pair in self._tracks.items()
                        if number - pair[1] <= self.max_missed + 1}
        candidates = [(overlap(det.box, prev.box), index, key)
                      for index, det in enumerate(detections)
                      for key, (prev, _) in self._tracks.items() if prev.label == det.label]
        matches: dict[int, int] = {}
        used = set()
        for score, index, key in sorted(candidates, reverse=True):
            if score >= .3 and index not in matches and key not in used:
                matches[index] = key
                used.add(key)
        result = []
        for index, det in enumerate(detections):
            key = matches.get(index)
            if key is None:
                key = self._next_id
                self._next_id += 1
            tracked = replace(det, track_id=key)
            self._tracks[key] = (tracked, number)
            result.append(tracked)
        return result
