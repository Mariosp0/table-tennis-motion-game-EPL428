"""Stroke recognition from the player's own example swings (until the board's
CNN takes over).

Each swing is described in the paddle's own (sensor) frame, so where the player
stands does not matter:
- the axis the paddle rotates about during the stroke (unit vector),
- how far it rotates,
- which way is up just before the swing (how the paddle is held),
- the peak acceleration.
A new swing gets the class of its nearest example swings (k nearest neighbours).
Templates live in data/stroke_templates.json, built by tools/make_templates.py.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEMPLATES = ROOT / "data" / "stroke_templates.json"
K = 3


def features(window, bias=(0.0, 0.0, 0.0), onset: int = 40) -> list[float] | None:
    """window: list of (ax, ay, az, gx, gy, gz) at 200 Hz with the onset at index `onset`."""
    if len(window) < onset + 50 or onset < 30:
        return None
    pre = window[onset - 30:onset - 10]
    up = [sum(s[i] for s in pre) / len(pre) for i in range(3)]
    n = math.sqrt(sum(c * c for c in up)) or 1.0
    up = [c / n for c in up]
    rot = [sum(s[3 + i] - bias[i] for s in window[onset - 10:onset + 50]) / 200.0 for i in range(3)]
    mag = math.sqrt(sum(c * c for c in rot)) or 1.0
    axis = [c / mag for c in rot]
    peak = max(math.sqrt(s[0] ** 2 + s[1] ** 2 + s[2] ** 2) for s in window[onset - 10:onset + 50])
    # Weights: rotation axis matters most, then the grip (up), then size and force.
    return [2.0 * c for c in axis] + [1.0 * c for c in up] + [min(mag, 360) / 180.0, min(peak, 12) / 8.0]


class StrokeId:
    def __init__(self, path: Path = TEMPLATES) -> None:
        self.examples: list[tuple[list[float], int]] = []
        if path.exists():
            data = json.loads(path.read_text())
            self.examples = [(e["f"], e["cls"]) for e in data["examples"]]

    def ready(self) -> bool:
        return len(self.examples) >= 3

    def classify(self, f: list[float] | None) -> tuple[int, float] | None:
        """(class 1..5, confidence 0..1), or None without templates."""
        if f is None or not self.ready():
            return None
        d = sorted((math.dist(f, e), c) for e, c in self.examples)[:K]
        votes: dict[int, float] = {}
        for dist, c in d:
            votes[c] = votes.get(c, 0.0) + 1.0 / (0.05 + dist)
        best = max(votes, key=votes.get)
        return best, votes[best] / sum(votes.values())
