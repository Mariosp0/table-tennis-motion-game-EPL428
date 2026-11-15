"""Ball flight, bounce, spin, net and out checks.

Coordinates in metres, seconds:
    x  across the table, 0 on the centre line, + to the player's right
    y  along the table, 0 at the player's end line, TABLE_L at the bot's end
    z  height of the ball centre above the table surface
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

TABLE_L = 2.74
TABLE_W = 1.525
HALF_L = TABLE_L / 2
NET_H = 0.1525
NET_OVERHANG = 0.1525
BALL_R = 0.02
FLOOR_Z = -0.76                 # table height
G = 9.81
DRAG = 0.11                     # 1/m, a = -DRAG * |v| * v (ping-pong ball in air)
SPIN_ACC = 4.0                  # m/s^2 of Magnus push at full spin and 8 m/s
SUBSTEP = 1 / 240

# Where each side meets the ball: just behind its own end line.
Y_HIT = {"player": -0.22, "bot": TABLE_L + 0.22}


def side_of(y: float) -> str:
    return "player" if y < HALF_L else "bot"


def other(side: str) -> str:
    return "bot" if side == "player" else "player"


@dataclass
class Ball:
    x: float
    y: float
    z: float
    vx: float = 0.0
    vy: float = 0.0
    vz: float = 0.0
    spin: float = 0.0           # +1 full topspin, -1 full backspin
    alive: bool = True

    def copy(self) -> "Ball":
        return replace(self)

    def speed_h(self) -> float:
        return math.hypot(self.vx, self.vy)


def step(b: Ball, dt: float = SUBSTEP, collide: bool = True) -> list[tuple[str, str | None]]:
    """Advance the ball by dt. Returns events: ("bounce", side), ("net", None), ("floor", None)."""
    v = math.sqrt(b.vx * b.vx + b.vy * b.vy + b.vz * b.vz)
    vh = math.hypot(b.vx, b.vy)
    b.vx += -DRAG * v * b.vx * dt
    b.vy += -DRAG * v * b.vy * dt
    b.vz += (-G - DRAG * v * b.vz - SPIN_ACC * b.spin * (vh / 8.0)) * dt
    y0 = b.y
    b.x += b.vx * dt
    b.y += b.vy * dt
    b.z += b.vz * dt
    events: list[tuple[str, str | None]] = []
    if not collide:
        return events

    # Net: crossing the centre plane below the tape.
    if (y0 - HALF_L) * (b.y - HALF_L) < 0 and abs(b.x) <= TABLE_W / 2 + NET_OVERHANG \
            and -0.05 < b.z < NET_H + BALL_R:
        b.y = HALF_L - math.copysign(BALL_R + 0.002, b.vy)
        b.vy *= -0.15
        b.vx *= 0.3
        b.vz = min(b.vz, 0.0) * 0.3
        b.spin = 0.0
        events.append(("net", None))

    # Table bounce.
    if b.vz < 0 and b.z <= BALL_R and abs(b.x) <= TABLE_W / 2 and 0.0 <= b.y <= TABLE_L:
        b.z = BALL_R
        e = 0.89 if b.spin >= 0 else 0.89 + 0.09 * b.spin   # backspin bounces lower
        b.vz = -b.vz * e
        b.vx *= 0.96
        b.vy *= 1 + (0.12 * b.spin if b.spin > 0 else 0.25 * b.spin)  # topspin kicks, backspin checks
        b.spin *= 0.6
        events.append(("bounce", side_of(b.y)))

    if b.z < FLOOR_Z + BALL_R:
        b.alive = False
        events.append(("floor", None))
    return events


def contact_ready(b: Ball, receiver: str, bounces_on_receiver: int) -> bool:
    """True when the receiver meets the ball: after exactly one bounce on their
    side, at their hitting plane, or earlier if a short ball is dropping low."""
    if bounces_on_receiver != 1:
        return False
    yh = Y_HIT[receiver]
    crossed = b.y <= yh if receiver == "player" else b.y >= yh
    dropping = b.vz < 0 and b.z < 0.14
    return crossed or dropping


def predict_contact(b: Ball, receiver: str, tmax: float = 3.0) -> tuple[float, Ball] | None:
    """Time until the receiver can hit this ball, and the ball at that moment."""
    s = b.copy()
    bounces = 0
    t = 0.0
    while t < tmax and s.alive:
        for kind, side in step(s):
            if kind == "bounce":
                if side != receiver:
                    return None
                bounces += 1
            elif kind == "net":
                return None
        t += SUBSTEP
        if bounces > 1:
            return None
        if contact_ready(s, receiver, bounces):
            return t, s
    return None


def _landing_distance(start: Ball, ux: float, uy: float, speed_h: float, vz: float, spin: float) -> float:
    s = Ball(start.x, start.y, start.z, ux * speed_h, uy * speed_h, vz, spin)
    t = 0.0
    while t < 3.0:
        step(s, 1 / 120, collide=False)
        t += 1 / 120
        if s.vz < 0 and s.z <= BALL_R:
            return (s.x - start.x) * ux + (s.y - start.y) * uy
    return 1e9


def aim(start: Ball, tx: float, ty: float, speed_h: float, spin: float) -> tuple[float, float, float]:
    """Velocity that makes a ball from `start` first touch the table plane at (tx, ty)."""
    dx, dy = tx - start.x, ty - start.y
    dist = math.hypot(dx, dy) or 1e-6
    ux, uy = dx / dist, dy / dist
    lo, hi = -6.0, 9.0
    if _landing_distance(start, ux, uy, speed_h, lo, spin) > dist:
        vz = lo
    elif _landing_distance(start, ux, uy, speed_h, hi, spin) < dist:
        vz = hi
    else:
        for _ in range(22):
            mid = (lo + hi) / 2
            if _landing_distance(start, ux, uy, speed_h, mid, spin) < dist:
                lo = mid
            else:
                hi = mid
        vz = (lo + hi) / 2
    return ux * speed_h, uy * speed_h, vz


def first_event(start: Ball, vel: tuple[float, float, float], spin: float) -> tuple[str, str | None]:
    """What the shot hits first: ("bounce", side), ("net", None) or ("floor", None)."""
    s = Ball(start.x, start.y, start.z, *vel, spin=spin)
    t = 0.0
    while t < 3.0 and s.alive:
        ev = step(s, 1 / 120)
        if ev:
            return ev[0]
        t += 1 / 120
    return ("floor", None)


def predict_bounce(b: Ball, tmax: float = 3.0) -> tuple[float, float] | None:
    """Where the ball will first touch the table, or None if it misses or hits the net."""
    s = b.copy()
    t = 0.0
    while t < tmax and s.alive:
        for kind, _ in step(s):
            if kind == "bounce":
                return s.x, s.y
            if kind == "net":
                return None
        t += SUBSTEP
    return None
