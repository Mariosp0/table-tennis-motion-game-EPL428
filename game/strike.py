"""Paddle-ball contact from the real paddle's motion.

paddle_strike() turns the paddle's velocity and face at contact into the ball's
outgoing velocity and spin with a rubber-contact model, names the stroke from
the result, and lets an assist pull near-misses onto the table.

Contact model (ball = hollow sphere, I = 2/3 m R^2; sticky rubber):
- relative velocity u = v_ball - v_paddle; the face whose outward normal opposes
  u takes the hit (forehand = red rubber = +normal, backhand = black = -normal);
  a face nearly edge-on to the ball's path is an edge hit,
- normal: restitution e = 0.85 - 0.01 |u_n| (clamped 0.55..0.88), so a faster
  paddle sends the ball faster, but not without limit,
- tangential: the rubber grips; the impulse brings the contact point to rolling
  (J_t = -2/5 m v_cp, the incoming spin included in v_cp), capped by friction
  0.9 J_n. That impulse also sets the new spin: brushing upwards gives topspin,
  chopping down gives backspin, brushing sideways gives sidespin, and the
  incoming spin pushes back (a flat hit on backspin dips into the net, a block
  on heavy topspin pops up).

Assist (0 = pure physics): a shot that lands on the opponent's half is kept as
it is. A miss is re-aimed only if a modest change to the launch puts it on the
table: same direction (within 3 + 12 * assist degrees), same spin, the vertical
speed changed by at most 0.8 + 5.0 * assist m/s and the pace scaled within
1 - 0.75 * assist .. 1 + 0.8 * assist (at the default 0.6: 3.8 m/s, 55-148 %).
Bigger misses stay misses ("net", "long", "wide"), so the swing still decides:
far too hard and open sails long, far too low goes into the net, edge-on
glances off.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass

from . import physics as ph
from .physics import Ball

Vec = tuple[float, float, float]

E_RUBBER_MAX, E_RUBBER_MIN = 0.88, 0.55
MU_RUBBER = 0.9
EDGE_COS = 0.08              # |n . u_hat| below this: the ball meets the blade edge-on. A blade is
                             # ~15 cm wide and 6 mm thick, so only a very flat approach finds the edge;
                             # shallower contacts are brushes (spin serves, loops) and are legal
EDGE_COS_SERVE = 0.03
MAX_PADDLE = 20.0            # m/s, cap on (noisy) measured paddle speed
MAX_BALL = 32.0              # m/s, cap on the outgoing speed
SPIN_MAX, SIDE_MAX = 1.6, 1.2
BLOCK_SPEED = 1.5            # paddle slower than this: a block
SERVE_SPEED = (3.5, 9.0)     # horizontal serve speed range, m/s
MARGIN = 0.08                # assisted shots land at least this far inside the table

NAMES = {
    "fh_drive": "Forehand drive", "bh_drive": "Backhand drive",
    "fh_loop": "Forehand loop", "bh_loop": "Backhand loop",
    "fh_chop": "Forehand chop", "bh_chop": "Backhand chop",
    "fh_push": "Forehand push", "bh_push": "Backhand push",
    "fh_block": "Forehand block", "bh_block": "Backhand block",
    "smash": "Smash", "lob": "Lob", "serve": "Serve",
}


@dataclass
class StrikeResult:
    vel: Vec                   # outgoing ball velocity, m/s
    spin: float                # topspin(+)/backspin(-), as physics.Ball.spin
    side: float                # sidespin, as physics.Ball.side
    kind: str                  # stroke name from skeleton.STROKE_KINDS (e.g. "fh_loop", "smash", "bh_block")
    label: str                 # for the HUD, e.g. "Forehand loop  ·  74 km/h  ·  heavy topspin"
    speed_kmh: float
    error: str | None          # None, "net", "long", "wide", "edge" (paddle edge-on or facing away)
    assisted: bool             # the assist nudged a near-miss onto the table


# ---- Small vector helpers ------------------------------------------------------
def _add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _mul(a, k):
    return (a[0] * k, a[1] * k, a[2] * k)


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _len(a):
    return math.sqrt(_dot(a, a))


def _unit(a):
    n = _len(a)
    return (a[0] / n, a[1] / n, a[2] / n) if n > 1e-9 else (0.0, 0.0, 0.0)


# ---- Words ---------------------------------------------------------------------
def spin_words(spin: float, side: float) -> str:
    if spin >= 0.6:
        w = "heavy topspin"
    elif spin >= 0.25:
        w = "topspin"
    elif spin > -0.25:
        w = "flat"
    elif spin > -0.6:
        w = "backspin"
    else:
        w = "heavy backspin"
    if abs(side) > 0.4:
        w += f"  ·  sidespin {'right' if side > 0 else 'left'}"
    return w


def _label(kind: str, vel: Vec, spin: float, side: float, error: str | None) -> tuple[str, float]:
    kmh = _len(vel) * 3.6
    name = NAMES.get(kind, kind)
    if error == "edge":
        return f"Off the edge  ·  {name}", kmh
    return f"{name}  ·  {kmh:.0f} km/h  ·  {spin_words(spin, side)}", kmh


# ---- Where a shot goes ---------------------------------------------------------
def _outcome(start: Ball, hitter: str) -> tuple[str, float, float]:
    """First thing the shot does: ("opp" | "own" | "net" | "out", x, y). For "out" (x, y) is
    where it came down through the table plane outside the table."""
    s = start.copy()
    t = 0.0
    dt = 1 / 240
    while t < 3.0 and s.alive:
        prev_z = s.z
        for kind, side in ph.step(s, dt):
            if kind == "net":
                return "net", s.x, s.y
            if kind == "bounce":
                return ("own" if side == hitter else "opp"), s.x, s.y
        if s.z <= ph.BALL_R < prev_z and s.vz < 0:
            return "out", s.x, s.y
        t += dt
    return "out", s.x, s.y


def _miss(hitter: str, outcome: str, x: float, y: float) -> tuple[str, float, float]:
    """Name a miss and say by how much: (error, beyond the far end, outside the side line), metres."""
    fwd = 1.0 if hitter == "player" else -1.0
    far_end = ph.TABLE_L if hitter == "player" else 0.0
    if outcome in ("net", "own"):
        return "net", 0.0, 0.0
    beyond = fwd * (y - far_end)
    wide = abs(x) - ph.TABLE_W / 2
    if fwd * (y - ph.HALF_L) < 0:          # came down on its own side outside the table
        return ("wide" if wide > 0 else "net"), 0.0, max(0.0, wide)
    if beyond > 0:
        return "long", beyond, max(0.0, wide)
    return "wide", 0.0, max(0.0, wide)


def _inside(hitter: str, x: float, y: float) -> tuple[float, float]:
    """Nearest target on the opponent's half at least MARGIN inside the edges."""
    fwd = 1.0 if hitter == "player" else -1.0
    hx = ph.TABLE_W / 2 - MARGIN
    tx = max(-hx, min(hx, x))
    if fwd > 0:
        ty = max(ph.HALF_L + 0.25, min(ph.TABLE_L - MARGIN, y))
    else:
        ty = min(ph.HALF_L - 0.25, max(MARGIN, y))
    return tx, ty


def _launch(contact: Ball, vel: Vec, spin: float, side: float) -> Ball:
    return Ball(contact.x, contact.y, contact.z, vel[0], vel[1], vel[2], spin=spin, side=side)


def _vz_for_net(contact: Ball, ux: float, uy: float, speed: float, spin: float, side: float,
                clear: float) -> float:
    """Smallest vz that clears the net tape by `clear` metres (false position; clearance grows with vz)."""
    def f(vz):
        c = ph.net_clearance(contact, (ux * speed, uy * speed, vz), spin, side, dt=1 / 120)
        return (c if c is not None else -1.0) - clear
    lo, hi = -6.0, 9.0
    flo, fhi = f(lo), f(hi)
    if flo >= 0:
        return lo
    if fhi <= 0:
        return hi
    vz = lo
    for _ in range(12):
        vz = hi - fhi * (hi - lo) / (fhi - flo)
        fv = f(vz)
        if abs(fv) < 0.004:
            break
        if fv < 0:
            lo, flo = vz, fv
            fhi *= 0.5 if fhi > 0 else 1.0
        else:
            hi, fhi = vz, fv
            flo *= 0.5 if flo < 0 else 1.0
    return vz


def _rescue(contact: Ball, out: Ball, hitter: str, miss: str, assist: float) -> Vec | None:
    """The smallest change to the launch that lands the shot on the opponent's half, within the
    assist's limits (vertical speed, pace, a few degrees of direction); None if the miss is too big.
    For each pace, the launch heights that clear the net and land before the far end form an
    interval; the swing's own vz is moved into it, trying paces closest to the swing's first
    (slower first for a long ball, faster first for one into the net or short)."""
    if assist <= 0:
        return None
    fwd = 1.0 if hitter == "player" else -1.0
    vh = math.hypot(out.vx, out.vy)
    if vh < 0.5 or out.vy * fwd < 0.3:
        return None                          # going sideways or backwards: no rescue
    dvz_max = 0.8 + 5.0 * assist
    s_lo, s_hi = 1.0 - 0.75 * assist, 1.0 + 0.8 * assist
    dang_max = math.radians(3.0 + 12.0 * assist)
    ang0 = math.atan2(out.vy, out.vx)
    far_line = ph.TABLE_L - MARGIN if fwd > 0 else MARGIN
    hx = ph.TABLE_W / 2 - MARGIN
    ux, uy = out.vx / vh, out.vy / vh
    # Bring the direction inside the side lines first (within the allowed angle).
    land_y = far_line - fwd * 0.4
    x_at = contact.x + (land_y - contact.y) * ux / uy
    if abs(x_at) > hx:
        want = math.atan2(land_y - contact.y, math.copysign(hx, x_at) - contact.x)
        dang = abs((want - ang0 + math.pi) % (2 * math.pi) - math.pi)
        if dang > dang_max:
            return None
        ux, uy = math.cos(want), math.sin(want)
    down = [1.0 - (1.0 - s_lo) * k / 5 for k in range(1, 6)]
    up = [1.0 + (s_hi - 1.0) * k / 5 for k in range(1, 6)]
    first, second = (down, up) if miss in ("long", "wide") else (up, down)
    d_far = (far_line - contact.y) / uy
    for sc in [1.0] + first + second[:3]:
        speed = max(vh * sc, 2.5) if sc > 1.0 else vh * sc
        vz_hi = ph._solve_vz(contact, ux, uy, speed, out.spin, out.side, d_far)
        vz_lo = _vz_for_net(contact, ux, uy, speed, out.spin, out.side, 0.03)
        if vz_lo >= vz_hi:
            continue
        pad = 0.08 * (vz_hi - vz_lo)
        for vz in (min(max(out.vz, vz_lo + pad), vz_hi - pad), (vz_lo + vz_hi) / 2):
            if abs(vz - out.vz) > dvz_max:
                continue
            vel = (ux * speed, uy * speed, vz)
            if _outcome(_launch(contact, vel, out.spin, out.side), hitter)[0] == "opp":
                return vel
    return None


def _serve_vel(contact: Ball, out: Ball, hitter: str, rng: random.Random) -> Vec:
    """Serve: land on the opponent's half in the direction and with roughly the pace of the swing."""
    fwd = 1.0 if hitter == "player" else -1.0
    vh = math.hypot(out.vx, out.vy)
    speed = max(SERVE_SPEED[0], min(SERVE_SPEED[1], vh))
    t = (speed - SERVE_SPEED[0]) / (SERVE_SPEED[1] - SERVE_SPEED[0])
    depth = 0.35 + 0.5 * t
    ty = ph.HALF_L + fwd * depth * ph.HALF_L
    if out.vy * fwd > 0.5:
        tx = contact.x + out.vx / out.vy * (ty - contact.y)
    else:
        tx = contact.x * 0.5
    hx = ph.TABLE_W / 2 - MARGIN
    tx = max(-hx, min(hx, tx))
    spin = max(-1.2, min(1.2, out.spin))
    side = max(-1.0, min(1.0, out.side))
    for d in (0.0, 0.12, 0.24, -0.12):
        for sp in (speed, speed * 0.85, speed * 0.7):
            yy = ty + fwd * d
            vel = ph.aim(contact, tx, yy, sp, spin, side)
            if _outcome(_launch(contact, vel, spin, side), hitter)[0] == "opp":
                return vel
    return ph.aim(contact, 0.0, ph.HALF_L + fwd * 0.6 * ph.HALF_L, SERVE_SPEED[0], 0.0, 0.0)


# ---- The strike ----------------------------------------------------------------
def _classify(contact: Ball, vp: Vec, out: Ball, forehand: bool, serve: bool, fwd: float) -> str:
    """Name the stroke by what the paddle did (its path through the ball); the spin words
    in the label then say what the ball does. Blocking a loop, for instance, really sends
    back a little backspin, but it is still a block, not a chop."""
    if serve:
        return "serve"
    s = "fh" if forehand else "bh"
    pspeed = _len(vp)
    speed = out.speed()
    vh = math.hypot(out.vx, out.vy)
    forward, up = vp[1] * fwd, vp[2]
    if pspeed < BLOCK_SPEED:
        return s + "_block"
    if contact.z > 0.25 and up < -1.0 and pspeed > 6.0 and speed > 13.0 and out.vz < 0.8:
        return "smash"
    if abs(out.vy) < 1.0 or forward < -0.5:
        return s + "_push"                   # a mishit that pops up or goes backwards
    if out.vz > 3.8 and vh < 8.0:
        return "lob"
    if up > 1.5 and up > 0.45 * max(forward, 0.0):
        return s + "_loop"                   # brushing up through the ball
    if up < -1.0 and up < -0.4 * max(forward, 0.0):
        return s + ("_push" if pspeed < 4.0 else "_chop")    # cutting down under the ball
    return s + "_drive"


def paddle_strike(ball: Ball, paddle_vel: Vec, normal: Vec, hitter: str, rng: random.Random,
                  assist: float = 0.6, serve: bool = False) -> StrikeResult:
    """ball: at contact. paddle_vel: m/s. normal: forehand-rubber normal (either face may hit).
    hitter: "player" (sends the ball towards +y) or "bot". assist 0..1."""
    assist = max(0.0, min(1.0, assist))
    vp = tuple(float(c) for c in paddle_vel)
    ps = _len(vp)
    if ps > MAX_PADDLE:
        vp = _mul(vp, MAX_PADDLE / ps)
    vb = (ball.vx, ball.vy, ball.vz)
    n = _unit(tuple(float(c) for c in normal))
    if n == (0.0, 0.0, 0.0):
        n = (0.0, 1.0 if hitter == "player" else -1.0, 0.0)
    w_in = ph.spin_vector(ball)
    u = _sub(vb, vp)
    us = _len(u)
    forehand = _dot(n, u) < 0
    nf = n if forehand else _mul(n, -1.0)
    un = _dot(u, nf)

    if us < 0.3 or abs(un) / max(us, 1e-9) < (EDGE_COS_SERVE if serve else EDGE_COS):
        # Edge-on: the ball glances off the edge of the blade.
        fwd = 1.0 if hitter == "player" else -1.0
        vel = (vb[0] * 0.2 + vp[0] * 0.3 + rng.gauss(0, 0.6), -vb[1] * 0.15 + vp[1] * 0.3 + fwd * 0.4,
               abs(vb[2]) * 0.3 + 1.2 + rng.uniform(0, 1.0))
        kind = ("fh" if forehand else "bh") + "_block"
        label, kmh = _label(kind, vel, 0.0, 0.0, "edge")
        return StrikeResult(vel, 0.0, 0.0, kind, label, kmh, "edge", False)

    # Normal impulse (per unit mass) with speed-dependent restitution.
    e = max(E_RUBBER_MIN, min(E_RUBBER_MAX, 0.85 - 0.01 * abs(un)))
    jn = -(1.0 + e) * un
    # Tangential: rubber grip, contact point at r = -R nf, incoming spin included.
    r = _mul(nf, -ph.BALL_R)
    vcp = _add(_sub(u, _mul(nf, un)), _cross(w_in, r))
    vcp = _sub(vcp, _mul(nf, _dot(vcp, nf)))
    c = _len(vcp)
    if c > 1e-9:
        f = 0.4 if 0.4 * c <= MU_RUBBER * jn else MU_RUBBER * jn / c
        jt = _mul(vcp, -f)
    else:
        jt = (0.0, 0.0, 0.0)
    u2 = _add(_add(u, _mul(nf, jn)), jt)
    vel = _add(vp, u2)
    sp = _len(vel)
    if sp > MAX_BALL:
        vel = _mul(vel, MAX_BALL / sp)
    w_out = _add(w_in, _mul(_cross(nf, jt), -1.5 / ph.BALL_R))
    out = _launch(ball, vel, 0.0, 0.0)
    ph.set_spin_vector(out, w_out)
    out.spin = max(-SPIN_MAX, min(SPIN_MAX, out.spin))
    out.side = max(-SIDE_MAX, min(SIDE_MAX, out.side))

    kind = _classify(ball, vp, out, forehand, serve, 1.0 if hitter == "player" else -1.0)
    error, assisted = None, False
    if serve:
        vel = _serve_vel(ball, out, hitter, rng)
        out = _launch(ball, vel, max(-1.2, min(1.2, out.spin)), max(-1.0, min(1.0, out.side)))
    else:
        outcome, lx, ly = _outcome(out, hitter)
        if outcome != "opp":
            miss, _beyond, _wide = _miss(hitter, outcome, lx, ly)
            fixed = _rescue(ball, out, hitter, miss, assist)
            if fixed is not None:
                out = _launch(ball, fixed, out.spin, out.side)
                assisted = True
            else:
                error = miss
    vel = (out.vx, out.vy, out.vz)
    label, kmh = _label(kind, vel, out.spin, out.side, error)
    return StrikeResult(vel, out.spin, out.side, kind, label, kmh, error, assisted)
