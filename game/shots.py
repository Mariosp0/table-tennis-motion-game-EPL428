"""Stroke -> ball return for the bots, the keyboard and the board's stroke classes.

(The player's real swings with a calibrated board go through game/strike.py instead.)

Timing (swing onset against the ideal moment):
    within 120 ms   clean hit
    120 to 250 ms   weak hit: 30% slower, error chance doubled
    over 250 ms     miss
    early / late    ball goes cross-court / down the line

Each stroke has a realistic spin (physics.Ball.spin: drive light topspin, loop
heavy topspin, slice backspin, smash nearly flat and fast) plus a touch of
sidespin, and the shot is aimed with that spin, so loops are launched higher
and dip, slices float. The incoming ball makes some strokes riskier: driving
into backspin goes into the net, blocking or driving heavy topspin goes long,
sidespin pulls the ball wide, very fast balls are harder for everything.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass

from . import physics as ph

CLEAN_S = 0.120
WEAK_S = 0.250


@dataclass(frozen=True)
class Stroke:
    name: str
    short: str
    base_speed: float      # m/s, horizontal
    spin: float            # physics.Ball.spin at full power: + topspin, - backspin
    base_error: float
    hand_side: str         # "fh" or "bh"
    side_sd: float = 0.06  # spread of the sidespin (physics.Ball.side)


STROKES = {
    1: Stroke("Forehand drive", "FH drive", 8.0, 0.35, 0.05, "fh"),
    2: Stroke("Backhand drive", "BH drive", 7.0, 0.30, 0.05, "bh"),
    3: Stroke("Forehand topspin", "FH topspin", 9.0, 0.85, 0.10, "fh", 0.10),
    4: Stroke("Backhand slice", "BH slice", 5.0, -0.60, 0.05, "bh", 0.12),
    5: Stroke("Smash", "Smash", 14.0, 0.20, 0.25, "fh", 0.03),
}
FOREHAND_STROKES = {1, 3, 5}


def grade(timing_err: float | None) -> str:
    if timing_err is None:
        return "clean"
    a = abs(timing_err)
    return "clean" if a <= CLEAN_S else "weak" if a <= WEAK_S else "miss"


@dataclass
class Shot:
    vel: tuple[float, float, float]
    spin: float
    grade: str
    error: str | None      # None, "net", "long", "wide"
    target: tuple[float, float]
    speed: float
    side: float = 0.0      # sidespin, as physics.Ball.side


def _incoming_risks(cls: int, incoming_spin: float, incoming_side: float,
                    incoming_speed: float | None) -> dict[str, float]:
    """Extra error chance by kind, from what the incoming ball is doing."""
    risk = {"net": 0.0, "long": 0.0, "wide": 0.0}
    drive_like = cls in (1, 2)
    if incoming_spin < -0.2:                       # backspin: drives dip into the net, loops lift it
        b = -incoming_spin - 0.2
        if drive_like:
            risk["net"] += min(0.35, 0.5 * b)
        elif cls == 5:
            risk["net"] += min(0.30, 0.45 * b)
        elif cls == 3:
            risk["net"] += min(0.08, 0.1 * b)
    if incoming_spin > 0.4:                        # heavy topspin: blocks and drives pop up long
        t = incoming_spin - 0.4
        if drive_like:
            risk["long"] += min(0.25, 0.4 * t)
        elif cls == 4:
            risk["long"] += min(0.35, 0.5 * t)     # chopping topspin is hard
        elif cls == 3:
            risk["long"] += min(0.08, 0.1 * t)
    if abs(incoming_side) > 0.2:                   # sidespin pulls the return wide
        risk["wide"] += min(0.2, 0.3 * (abs(incoming_side) - 0.2))
    if incoming_speed is not None and incoming_speed > 10.0:
        extra = min(0.25, 0.02 * (incoming_speed - 10.0))
        risk["net"] += extra * 0.4
        risk["long"] += extra * 0.4
        risk["wide"] += extra * 0.2
    return risk


def hit(contact: ph.Ball, hitter: str, cls: int, power: float, timing_err: float | None,
        body_side: str, incoming_spin: float, bounce_apex: float, rng: random.Random,
        speed_mult: float = 1.0, extra_error: float = 0.0, force_error: str | None = None,
        aim_x: float | None = None, serve: bool = False, aim: float | None = None, *,
        incoming_side: float = 0.0, incoming_speed: float | None = None) -> Shot | None:
    """Return the shot for a swing, or None for a miss (timing over 250 ms).
    aim: -1..1 from the swing itself (+1 = cross-court, -1 = down the line); timing adds a little.
    incoming_side / incoming_speed: the ball's sidespin and speed at contact (riskier returns)."""
    g = grade(timing_err)
    if g == "miss":
        return None
    st = STROKES[cls]
    power = max(0.0, min(1.0, power))
    speed = st.base_speed * (0.6 + 0.8 * power) * speed_mult
    p_err = st.base_error
    if cls == 5:
        p_err = 0.60 if bounce_apex < 0.30 else 0.25
    if body_side != st.hand_side:
        p_err += 0.15                       # stroke on the wrong side of the body
    if g == "weak":
        speed *= 0.7
        p_err *= 2
    p_err += extra_error
    if serve:
        speed *= 0.6
        p_err = extra_error

    error = force_error
    if error is None and not serve:
        for kind, p in _incoming_risks(cls, incoming_spin, incoming_side, incoming_speed).items():
            if p > 0 and rng.random() < p:
                error = kind
                break
    if error is None and rng.random() < p_err:
        error = rng.choices(["net", "long", "wide"], weights=[0.4, 0.4, 0.2])[0]

    # Direction: +1 when the hitter sends the ball towards +y.
    fwd = 1.0 if hitter == "player" else -1.0
    far_end = ph.TABLE_L if hitter == "player" else 0.0

    # Direction follows timing: early -> cross-court, late -> down the line.
    s = 0.0 if timing_err is None else max(-1.0, min(1.0, timing_err / CLEAN_S))
    if aim is not None:
        s = max(-1.0, min(1.0, -0.85 * aim + 0.15 * s))
    side_sign = 1.0 if contact.x >= 0 else -1.0
    line_x, cross_x = side_sign * 0.50, -side_sign * 0.50
    t = (s + 1) / 2
    tx = cross_x * (1 - t) + line_x * t + rng.gauss(0, 0.08)
    if aim_x is not None:
        tx = aim_x + rng.gauss(0, 0.08)
    tx = max(-0.62, min(0.62, tx))
    # Depth follows power: a harder swing lands deeper.
    depth = 0.45 + 0.45 * power + rng.gauss(0, 0.06) if not serve else rng.uniform(0.6, 0.8)
    depth = max(0.35, min(0.95, depth))
    ty = ph.HALF_L + fwd * depth * ph.HALF_L

    if error == "long":
        ty = far_end + fwd * rng.uniform(0.12, 0.45)
    elif error == "wide":
        tx = math.copysign(ph.TABLE_W / 2 + rng.uniform(0.08, 0.3), tx if tx else 1.0)

    spin = st.spin * (0.5 + 0.5 * power)
    side = max(-0.5, min(0.5, rng.gauss(0.0, st.side_sd)))
    if serve:
        spin *= 0.6
    vel = ph.aim(contact, tx, ty, speed, spin, side)

    if error is None:
        # Make sure a planned good shot clears the net (topspin dips): aim deeper, then slower.
        ok = False
        for attempt in range(8):
            kind, bside = ph.first_event(contact, vel, spin, side)
            clear = ph.net_clearance(contact, vel, spin, side)
            if kind == "bounce" and bside != hitter and (clear is None or clear > 0.02):
                ok = True
                break
            if attempt < 5:
                ty = min(far_end - fwd * 0.08, ty + fwd * 0.15) if hitter == "player" \
                    else max(far_end - fwd * 0.08, ty + fwd * 0.15)
            else:
                speed *= 0.85
            vel = ph.aim(contact, tx, ty, speed, spin, side)
        if not ok:
            spin, side = spin * 0.5, 0.0
            vel = ph.aim(contact, tx, ph.HALF_L + fwd * 0.7 * ph.HALF_L, min(speed, 7.0), spin, side)
    elif error == "net":
        vx, vy, vz = vel
        for _ in range(12):
            if ph.first_event(contact, (vx, vy, vz), spin, side)[0] == "net":
                break
            vz -= 0.35
        vel = (vx, vy, vz)
    return Shot(vel, spin, g, error, (tx, ty), speed, side)
