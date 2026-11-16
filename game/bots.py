"""Scripted opponents.

The plan's three levels (easy / medium / hard) are still there for the command
line and the tests; the menu plays a ladder of rival bots (game/career.py),
each a Level of its own.

    level    timing spread  unforced errors  strokes
    easy     120 ms         20%              drives only, 70% speed
    medium    70 ms         10%              drives and slice
    hard      35 ms          4%              all, aims at your weaker side

Against spin the bots pick sensible strokes: backspin is lifted with a loop or
chopped back, heavy topspin is blocked (or countered with a loop), high balls
are smashed. Bots that only drive have to drive into backspin and block
topspin with drives, and pay for it in errors (see shots.hit). BotSwing.kind
names the stroke in skeleton.STROKE_KINDS for the animation.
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
    strokes: str          # drives | drives+slice | all
    speed: float          # shot speed multiplier
    aim_weak: bool
    move_speed: float = 2.4   # m/s sideways
    smash_bias: float = 0.7   # chance to smash a high ball ("all" strokes only)


LEVELS = {
    "easy": Level("Easy", 0.120, 0.20, "drives", 0.70, False, 1.8),
    "medium": Level("Medium", 0.070, 0.10, "drives+slice", 0.85, False, 2.4),
    "hard": Level("Hard", 0.035, 0.04, "all", 1.00, True, 3.0),
}

_KIND = {1: "fh_drive", 2: "bh_drive", 3: "fh_loop", 4: "bh_chop", 5: "smash"}


@dataclass
class BotSwing:
    cls: int
    power: float
    timing_err: float
    force_error: str | None
    aim_x: float | None
    kind: str = ""        # animation hint from skeleton.STROKE_KINDS, e.g. "fh_loop", "bh_chop", "fh_block"


class ScriptedBot:
    def __init__(self, level: str | Level, rng: random.Random):
        self.level = LEVELS[level] if isinstance(level, str) else level
        self.rng = rng

    @staticmethod
    def body_side(contact_x: float) -> str:
        # The bot faces the player (towards -y); a right-hander's forehand is at -x.
        return "fh" if contact_x < 0 else "bh"

    def swing(self, contact: ph.Ball, incoming_spin: float, player_weak_x: float | None,
              rel_x: float | None = None, incoming_side: float = 0.0) -> BotSwing:
        """rel_x: ball position relative to the bot's body (defaults to absolute x)."""
        lv, rng = self.level, self.rng
        side = self.body_side(contact.x if rel_x is None else rel_x)
        fh = side == "fh"
        high = contact.z > 0.38
        backspin = incoming_spin < -0.3
        topspin = incoming_spin > 0.5
        fast = contact.speed_h() > 6.5
        power = rng.uniform(0.45, 0.9)
        block = False
        if lv.strokes == "drives":
            cls = 1 if fh else 2
            if topspin or fast:
                power, block = rng.uniform(0.3, 0.55), True
        elif lv.strokes == "drives+slice":
            if high and rng.random() < 0.35:
                cls, power = (1 if fh else 2), rng.uniform(0.8, 1.0)
            elif backspin:
                cls = 4 if not fh else 1               # chop it back on the backhand, lift-drive on the forehand
                if fh:
                    power = rng.uniform(0.4, 0.7)
            elif topspin or fast:
                cls, power, block = (1 if fh else 2), rng.uniform(0.35, 0.6), True
            elif not fh and rng.random() < 0.35:
                cls = 4
            else:
                cls = 1 if fh else 2
        else:
            if high and rng.random() < lv.smash_bias:
                cls, power = 5, rng.uniform(0.7, 1.0)
            elif backspin:
                if fh:
                    cls = 3                            # loop lifts backspin
                else:
                    cls = 4 if rng.random() < 0.55 else 2
            elif topspin:
                if fh and rng.random() < 0.5:
                    cls = 3                            # counter-loop
                else:
                    cls, power, block = (1 if fh else 2), rng.uniform(0.35, 0.6), True
            elif fh:
                cls = 3 if rng.random() < 0.6 else 1
            else:
                cls = 4 if rng.random() < 0.3 else 2
        # Fast balls are harder to reach: timing spreads more above 4.5 m/s at contact.
        spread = lv.timing_spread * max(1.0, contact.speed_h() / 4.5) ** 2
        timing = rng.gauss(0.0, spread)
        force = None
        if rng.random() < lv.unforced:
            force = rng.choices(["net", "long", "wide"], weights=[0.4, 0.4, 0.2])[0]
        aim = player_weak_x if lv.aim_weak and rng.random() < 0.7 else None
        kind = _KIND[cls]
        if block and cls in (1, 2):
            kind = "fh_block" if cls == 1 else "bh_block"
        return BotSwing(cls, power, timing, force, aim, kind)

    def serve_fault(self) -> str | None:
        return "net" if self.rng.random() < self.level.unforced / 4 else None
