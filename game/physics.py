"""Ball flight, bounce, spin, net and out checks.

Coordinates in metres, seconds:
    x  across the table, 0 on the centre line, + to the player's right
    y  along the table, 0 at the player's end line, TABLE_L at the bot's end
    z  height of the ball centre above the table surface

Spin is stored relative to the ball's direction of travel, as two numbers:
    spin  +1 = full topspin, -1 = full backspin (SPIN_REF rad/s about z_hat x v_hat)
    side  +1 = full sidespin curving the ball to the hitter's right (omega = -SPIN_REF * z_hat)
so "topspin" keeps meaning topspin whichever way the ball flies. Flight uses
quadratic drag and the Magnus force a = K_M (omega x v); a bounce on the table
is an impulse with friction on a hollow sphere (sliding or rolling), which
changes both the velocity and the spin: topspin kicks forward and low,
backspin checks and sits up, and pure sidespin (vertical axis) gives no kick.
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
BALL_M = 0.0027                 # kg (only ratios matter below; kept for reference)
FLOOR_Z = -0.76                 # table height
SETTLE_VZ = 0.35                # m/s: a touch slower than this is rolling, not a bounce
ROLL_DECEL = 0.6                # m/s^2: a rolling ball slows down on the table
G = 9.81
DRAG = 0.13                     # 1/m: a = -DRAG * |v| * v  (0.5 rho Cd A / m, Cd ~ 0.47)
SPIN_REF = 300.0                # rad/s (~48 rev/s) for spin = 1 or side = 1
K_M = 0.0050                    # Magnus: a = K_M * (omega x v), omega in rad/s
MU_TABLE = 0.25                 # ball-table friction
E_TABLE_MAX, E_TABLE_MIN = 0.92, 0.80     # table restitution, a little lower for hard impacts
SUBSTEP = 1 / 240

_KS = K_M * SPIN_REF            # Magnus acceleration per (m/s) at spin = 1
_ROLL = 1.5 / BALL_R            # hollow sphere: domega = (1.5 / R) * (impulse per unit mass)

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
    spin: float = 0.0           # +1 full topspin, -1 full backspin (relative to the direction of travel)
    alive: bool = True
    side: float = 0.0           # sidespin: +1 full, curving to the hitter's right

    def copy(self) -> "Ball":
        return replace(self)

    def speed_h(self) -> float:
        return math.hypot(self.vx, self.vy)

    def speed(self) -> float:
        return math.sqrt(self.vx * self.vx + self.vy * self.vy + self.vz * self.vz)


# ---- Spin as a 3D vector --------------------------------------------------------
def _travel(vx: float, vy: float, fallback_vy: float = 1.0) -> tuple[float, float]:
    vh = math.hypot(vx, vy)
    if vh > 1e-6:
        return vx / vh, vy / vh
    return 0.0, (1.0 if fallback_vy >= 0 else -1.0)


def spin_vector(b: Ball) -> tuple[float, float, float]:
    """The ball's angular velocity in rad/s (world frame)."""
    ux, uy = _travel(b.vx, b.vy)
    s = SPIN_REF * b.spin
    return (-s * uy, s * ux, -SPIN_REF * b.side)


def set_spin_vector(b: Ball, w: tuple[float, float, float]) -> None:
    """Store an angular velocity (rad/s) as (spin, side) relative to the ball's current travel.
    The part along the direction of travel (gyro spin) has no effect in flight and is dropped."""
    ux, uy = _travel(b.vx, b.vy)
    b.spin = (-w[0] * uy + w[1] * ux) / SPIN_REF
    b.side = -w[2] / SPIN_REF


# ---- Flight --------------------------------------------------------------------
def _accel(vx: float, vy: float, vz: float, spin: float, side: float) -> tuple[float, float, float]:
    v = math.sqrt(vx * vx + vy * vy + vz * vz)
    ax = -DRAG * v * vx
    ay = -DRAG * v * vy
    az = -G - DRAG * v * vz
    if spin or side:
        vh = math.hypot(vx, vy)
        if vh > 1e-6:
            # K_M * (omega x v) with omega = SPIN_REF * (spin * z_hat x v_hat - side * z_hat)
            ax += _KS * (spin * vx * vz / vh + side * vy)
            ay += _KS * (spin * vy * vz / vh - side * vx)
            az -= _KS * spin * vh
    return ax, ay, az


def _bounce_table(b: Ball) -> None:
    """Impulse bounce on the table: restitution on the normal, friction on the contact point,
    sliding or ending in rolling (hollow sphere, I = 2/3 m R^2)."""
    vx, vy, vz = b.vx, b.vy, b.vz
    ux, uy = _travel(vx, vy)
    s = SPIN_REF * b.spin
    wx, wy, wz = -s * uy, s * ux, -SPIN_REF * b.side
    speed_n = -vz
    e = min(E_TABLE_MAX, max(E_TABLE_MIN, E_TABLE_MAX - 0.012 * speed_n))
    jn = (1.0 + e) * speed_n                      # normal impulse per unit mass
    # Contact point (r = -R z_hat) velocity: v + omega x r
    cx = vx - BALL_R * wy
    cy = vy + BALL_R * wx
    c = math.hypot(cx, cy)
    if c > 1e-9:
        need, limit = 0.4 * c, MU_TABLE * jn       # 0.4 = 2/5: impulse that ends sliding (rolling)
        f = 0.4 if need <= limit else limit / c
        jx, jy = -f * cx, -f * cy
        vx += jx
        vy += jy
        wx += _ROLL * jy                          # omega += (r x J) / I = -(1.5/R) z_hat x J
        wy -= _ROLL * jx
    b.vx, b.vy, b.vz = vx, vy, e * speed_n
    ux, uy = _travel(vx, vy, b.vy)
    b.spin = (-wx * uy + wy * ux) / SPIN_REF
    b.side = -wz / SPIN_REF


def step(b: Ball, dt: float = SUBSTEP, collide: bool = True) -> list[tuple[str, str | None]]:
    """Advance the ball by dt. Returns events: ("bounce", side), ("net", None), ("floor", None)."""
    vx, vy, vz = b.vx, b.vy, b.vz
    v = math.sqrt(vx * vx + vy * vy + vz * vz)
    ax = -DRAG * v * vx
    ay = -DRAG * v * vy
    az = -G - DRAG * v * vz
    spin, side = b.spin, b.side
    if spin or side:
        vh = math.hypot(vx, vy)
        if vh > 1e-6:
            ax += _KS * (spin * vx * vz / vh + side * vy)
            ay += _KS * (spin * vy * vz / vh - side * vx)
            az -= _KS * spin * vh
    b.vx = vx = vx + ax * dt
    b.vy = vy = vy + ay * dt
    b.vz = vz = vz + az * dt
    x0, y0, z0 = b.x, b.y, b.z
    b.x = x0 + vx * dt
    b.y = y1 = y0 + vy * dt
    b.z = z0 + vz * dt
    events: list[tuple[str, str | None]] = []
    if not collide:
        return events

    # Net: crossing the centre plane low enough to touch the mesh or the tape.
    if (y0 - HALF_L) * (y1 - HALF_L) < 0:
        f = (HALF_L - y0) / (y1 - y0)
        xc = x0 + (b.x - x0) * f
        zc = z0 + (b.z - z0) * f
        if abs(xc) <= TABLE_W / 2 + NET_OVERHANG and -0.05 < zc < NET_H + BALL_R:
            if zc < NET_H - 0.5 * BALL_R:
                # Into the mesh: the ball dies and drops on the hitter's side.
                b.y = HALF_L - math.copysign(BALL_R + 0.002, b.vy)
                b.vy *= -0.12
                b.vx *= 0.3
                b.vz = min(b.vz, 0.0) * 0.3
                b.spin = b.side = 0.0
            else:
                # Clips the tape: slows down and pops up, and may trickle over.
                b.vy *= 0.4
                b.vx *= 0.6
                b.vz = abs(b.vz) * 0.3 + 0.8
                b.spin *= 0.3
                b.side *= 0.3
            events.append(("net", None))

    # Table bounce. A touch too slow to bounce means the ball is rolling: it stays on the
    # table and slows down, with no bounce event. Without this a settling ball "bounced"
    # on every substep (240 times a second), each with a bounce sound.
    if b.vz < 0 and b.z <= BALL_R and abs(b.x) <= TABLE_W / 2 and 0.0 <= b.y <= TABLE_L:
        b.z = BALL_R
        if -b.vz < SETTLE_VZ:
            b.vz = 0.0
            vh = math.hypot(b.vx, b.vy)
            if vh > 1e-6:
                k = max(0.0, vh - ROLL_DECEL * dt) / vh
                b.vx *= k
                b.vy *= k
        else:
            _bounce_table(b)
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


# ---- Aiming --------------------------------------------------------------------
def _land(x: float, y: float, z: float, vx: float, vy: float, vz: float, spin: float, side: float,
          dt: float = 1 / 120, tmax: float = 3.0) -> tuple[float, float] | None:
    """Where a free-flying ball (no net, no table edges) comes down to the table plane."""
    t = 0.0
    while t < tmax:
        v = math.sqrt(vx * vx + vy * vy + vz * vz)
        ax = -DRAG * v * vx
        ay = -DRAG * v * vy
        az = -G - DRAG * v * vz
        if spin or side:
            vh = math.hypot(vx, vy)
            if vh > 1e-6:
                ax += _KS * (spin * vx * vz / vh + side * vy)
                ay += _KS * (spin * vy * vz / vh - side * vx)
                az -= _KS * spin * vh
        vx += ax * dt
        vy += ay * dt
        vz += az * dt
        px, py, pz = x, y, z
        x += vx * dt
        y += vy * dt
        z += vz * dt
        t += dt
        if vz < 0 and z <= BALL_R:
            f = (pz - BALL_R) / (pz - z) if pz != z else 1.0
            return px + (x - px) * f, py + (y - py) * f
    return None


def _along(start: Ball, ux: float, uy: float, speed_h: float, vz: float, spin: float, side: float) -> float:
    land = _land(start.x, start.y, start.z, ux * speed_h, uy * speed_h, vz, spin, side)
    if land is None:
        return 1e9
    return (land[0] - start.x) * ux + (land[1] - start.y) * uy


def _solve_vz(start: Ball, ux: float, uy: float, speed_h: float, spin: float, side: float, dist: float) -> float:
    """vz that makes the landing distance along (ux, uy) equal dist (Illinois false position)."""
    lo, hi = -6.0, 9.0
    flo = _along(start, ux, uy, speed_h, lo, spin, side) - dist
    if flo >= 0:
        return lo
    fhi = _along(start, ux, uy, speed_h, hi, spin, side) - dist
    if fhi <= 0:
        return hi
    side_kept = 0
    vz = (lo + hi) / 2
    for _ in range(14):
        vz = hi - fhi * (hi - lo) / (fhi - flo)
        f = _along(start, ux, uy, speed_h, vz, spin, side) - dist
        if abs(f) < 0.003:
            break
        if f < 0:
            lo, flo = vz, f
            if side_kept == -1:
                fhi *= 0.5
            side_kept = -1
        else:
            hi, fhi = vz, f
            if side_kept == 1:
                flo *= 0.5
            side_kept = 1
    return vz


def aim(start: Ball, tx: float, ty: float, speed_h: float, spin: float, side: float = 0.0) -> tuple[float, float, float]:
    """Velocity that makes a ball from `start` with this spin first touch the table plane at (tx, ty).
    Sidespin bends the flight, so the launch direction is turned until the ball curves onto the target."""
    dx, dy = tx - start.x, ty - start.y
    dist = math.hypot(dx, dy) or 1e-6
    target_ang = math.atan2(dy, dx)
    ang = target_ang
    ux, uy = math.cos(ang), math.sin(ang)
    vz = _solve_vz(start, ux, uy, speed_h, spin, side, dist)
    if side:
        for _ in range(3):
            land = _land(start.x, start.y, start.z, ux * speed_h, uy * speed_h, vz, spin, side)
            if land is None:
                break
            err = math.atan2(land[1] - start.y, land[0] - start.x) - target_ang
            err = (err + math.pi) % (2 * math.pi) - math.pi
            if abs(err) < 0.002:
                break
            ang -= err
            ux, uy = math.cos(ang), math.sin(ang)
            vz = _solve_vz(start, ux, uy, speed_h, spin, side, dist)
    return ux * speed_h, uy * speed_h, vz


def first_event(start: Ball, vel: tuple[float, float, float], spin: float, side: float = 0.0) -> tuple[str, str | None]:
    """What the shot hits first: ("bounce", side), ("net", None) or ("floor", None)."""
    s = Ball(start.x, start.y, start.z, *vel, spin=spin, side=side)
    t = 0.0
    while t < 3.0 and s.alive:
        ev = step(s, SUBSTEP)               # the game's own step, so the check matches the real flight
        if ev:
            return ev[0]
        t += SUBSTEP
    return ("floor", None)


def net_clearance(start: Ball, vel: tuple[float, float, float], spin: float, side: float = 0.0,
                  dt: float = 1 / 240) -> float | None:
    """Height of the ball's bottom above the net tape when it crosses the net plane (None if it never does)."""
    x, y, z = start.x, start.y, start.z
    vx, vy, vz = vel
    t = 0.0
    while t < 2.0:
        ax, ay, az = _accel(vx, vy, vz, spin, side)
        vx += ax * dt
        vy += ay * dt
        vz += az * dt
        py, pz = y, z
        x += vx * dt
        y += vy * dt
        z += vz * dt
        t += dt
        if (py - HALF_L) * (y - HALF_L) <= 0 and py != y:
            f = (HALF_L - py) / (y - py)
            return pz + (z - pz) * f - BALL_R - NET_H
        if z < -0.2:
            return None
    return None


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
