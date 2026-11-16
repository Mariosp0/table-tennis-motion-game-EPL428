"""The player's real paddle as the board measures it (produced by game/motion.py).

World frame as in game/skeleton.py: x right, y towards the net/bot, z up. Only
available after the live-paddle calibration (menu: C), which fixes which way the
sensor's axes point on the paddle and which way is "towards the net".
"""
from __future__ import annotations

from dataclasses import dataclass

Vec = tuple[float, float, float]


@dataclass
class PaddleState:
    t: float               # game/PC monotonic time this state describes
    normal: Vec            # unit outward normal of the forehand (red) rubber
    handle: Vec            # unit axis from the grip towards the blade tip
    vel: Vec               # paddle (board) velocity, m/s
    omega: Vec             # angular velocity, rad/s
    disp: Vec              # displacement from the rest position, m; drifts back to (0, 0, 0) when still
    speed: float           # |vel|, m/s
    still: bool            # the paddle is at rest
    age: float             # seconds from the newest sample used to t (how far it was predicted ahead)
