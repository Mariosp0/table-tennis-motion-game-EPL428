"""Scripted opponents (plan: easy / medium / hard).

    level    timing spread  unforced errors  strokes
    easy     120 ms         20%              drives only, 70% speed
    medium    70 ms         10%              drives and slice
    hard      35 ms          4%              all, aims at your weaker side
"""
from __future__ import annotations

import random
from dataclasses import dataclass

from . import physics as ph


@dataclass(frozen=True)
class Level:
    name: str
    timing_spread: float
    unforced: float
    strokes: str
    speed: float
    aim_weak: bool


LEVELS = {
    "easy": Level("Easy", 0.120, 0.20, "drives", 0.70, False),
    "medium": Level("Medium", 0.070, 0.10, "drives+slice", 0.85, False),
    "hard": Level("Hard", 0.035, 0.04, "all", 1.00, True),
}


@dataclass
class BotSwing:
    cls: int
    power: float
    timing_err: float
    force_error: str | None
    aim_x: float | None


class ScriptedBot:
    def __init__(self, level: str, rng: random.Random):
        self.level = LEVELS[level]
        self.rng = rng

    @staticmethod
    def body_side(contact_x: float) -> str:
        # The bot faces the player (towards -y); a right-hander's forehand is at -x.
        return "fh" if contact_x < 0 else "bh"

    def swing(self, contact: ph.Ball, incoming_spin: float, player_weak_x: float | None,
              rel_x: float | None = None) -> BotSwing:
        """rel_x: ball position relative to the bot's body (defaults to absolute x)."""
        lv, rng = self.level, self.rng
        side = self.body_side(contact.x if rel_x is None else rel_x)
        if lv.strokes == "drives":
            cls = 1 if side == "fh" else 2
        elif lv.strokes == "drives+slice":
            if side == "bh" and (incoming_spin < -0.3 or rng.random() < 0.35):
                cls = 4
            else:
                cls = 1 if side == "fh" else 2
        else:
            if contact.z > 0.38 and rng.random() < 0.7:
                cls = 5
            elif side == "fh":
                cls = 3 if rng.random() < 0.6 else 1
            else:
                cls = 4 if incoming_spin < -0.3 or rng.random() < 0.3 else 2
        # Fast balls are harder to reach: timing spreads more above 4.5 m/s at contact.
        spread = lv.timing_spread * max(1.0, contact.speed_h() / 4.5) ** 2
        timing = rng.gauss(0.0, spread)
        force = None
        if rng.random() < lv.unforced:
            force = rng.choices(["net", "long", "wide"], weights=[0.4, 0.4, 0.2])[0]
        aim = player_weak_x if lv.aim_weak and rng.random() < 0.7 else None
        return BotSwing(cls, rng.uniform(0.45, 0.9), timing, force, aim)

    def serve_fault(self) -> str | None:
        return "net" if self.rng.random() < self.level.unforced / 4 else None
