"""Full-body table-tennis animation for both players.

Animator.update(AnimInput) -> Skeleton, once per frame per player. The body is
built in the player's own frame (a = their right, b = forward towards the net,
c = up from the floor) and only converted to the world at the end, so the player
and the bot (who faces the other way) share every rule. Strokes are authored for
a right-hander in "stroke coordinates" (p = towards the paddle hand, b, c) and
mirrored for left-handers.

What it does
- Stance: athletic ready position (feet wider than the shoulders, knees bent,
  forward lean, paddle in front at table height, free arm forward).
- Footwork: side-shuffle steps that keep the feet under the body. A planted foot
  never slides; a foot that would have to stretch too far takes a step. A small
  split step when the opponent hits.
- Strokes (StrokePlan, every kind in skeleton.STROKE_KINDS): a paddle path with a
  backswing, a forward swing that reaches contact_pos exactly at contact_time
  while still accelerating, a follow-through and a recovery to ready; the face
  turns along the path (closed for loops, open for chops and pushes, ...).
  Power makes the swing bigger and faster.
- Live paddle (AnimInput.live, the real paddle): orientation 1:1, position =
  rest + measured displacement, pulled onto the ball in the last 0.12 s before
  contact (contact magnetism) and released after.
- Upper body: shoulders and hips turn with the paddle (back on the backswing,
  through on the follow-through), weight shifts between the feet, the body leans
  and lunges to reach wide or low balls, the head follows the ball, the free arm
  balances.
- Arms: two-bone IK. The elbow is chosen on its circle of solutions so that the
  forearm, hand and paddle keep clear of the torso and head (backhands pass in
  front of the body); the paddle itself is pushed out of the torso and head if a
  target would put it inside; bone lengths never change.
- Moods: serve_wait (ball held in the free hand), point_won (fist pump),
  point_lost (head drop), idle.
Everything that is not a keyframed path is smoothed with critically damped springs.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from . import physics as ph
from .skeleton import AnimInput, PaddlePose, Skeleton, StrokePlan

Vec = tuple[float, float, float]
FLOOR = ph.FLOOR_Z
TABLE_C = -FLOOR                     # table surface height above the floor (0.76 m)
BLADE_R = 0.078                      # blade "radius" (a 15 x 15.8 cm blade)
GRIP = 0.12                          # hand centre -> blade centre, along the handle
NECK_L = 0.075                       # blade centre -> where the handle meets the blade
MAGNET_IN, MAGNET_OUT = 0.12, 0.15   # live paddle: blend onto the ball before / after contact
CLEAR = 0.022                        # extra clearance kept between arm / paddle and the torso


# ---- Vectors ----------------------------------------------------------------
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
    return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


def _unit(a, fallback=(0.0, 0.0, 1.0)):
    n = _len(a)
    return (a[0] / n, a[1] / n, a[2] / n) if n > 1e-9 else fallback


def _lerp(a, b, t):
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t)


def _clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def _smooth(u):
    u = _clamp(u, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def _hermite(p0, p1, m0, m1, u):
    """Cubic Hermite; m0 / m1 are tangents already multiplied by the segment duration."""
    u2, u3 = u * u, u * u * u
    h00, h10, h01, h11 = 2 * u3 - 3 * u2 + 1, u3 - 2 * u2 + u, -2 * u3 + 3 * u2, u3 - u2
    return (h00 * p0[0] + h10 * m0[0] + h01 * p1[0] + h11 * m1[0],
            h00 * p0[1] + h10 * m0[1] + h01 * p1[1] + h11 * m1[1],
            h00 * p0[2] + h10 * m0[2] + h01 * p1[2] + h11 * m1[2])


def closest_on_segment(p, a, b):
    ab = _sub(b, a)
    den = _dot(ab, ab)
    t = 0.0 if den < 1e-12 else _clamp(_dot(_sub(p, a), ab) / den, 0.0, 1.0)
    return _add(a, _mul(ab, t))


def segment_distance(p1, q1, p2, q2) -> float:
    """Shortest distance between segments p1-q1 and p2-q2."""
    c1, c2 = segment_closest(p1, q1, p2, q2)
    return _len(_sub(c1, c2))


def segment_closest(p1, q1, p2, q2):
    """Closest points (on p1-q1, on p2-q2) between two segments (Ericson, Real-Time Collision Detection)."""
    d1, d2, r = _sub(q1, p1), _sub(q2, p2), _sub(p1, p2)
    a, e, f = _dot(d1, d1), _dot(d2, d2), _dot(d2, r)
    eps = 1e-12
    if a <= eps and e <= eps:
        return p1, p2
    if a <= eps:
        s, t = 0.0, _clamp(f / e, 0.0, 1.0)
    else:
        c = _dot(d1, r)
        if e <= eps:
            t, s = 0.0, _clamp(-c / a, 0.0, 1.0)
        else:
            b = _dot(d1, d2)
            den = a * e - b * b
            s = _clamp((b * f - c * e) / den, 0.0, 1.0) if den > eps else 0.0
            t = (b * s + f) / e
            if t < 0.0:
                t, s = 0.0, _clamp(-c / a, 0.0, 1.0)
            elif t > 1.0:
                t, s = 1.0, _clamp((b - c) / a, 0.0, 1.0)
    return _add(p1, _mul(d1, s)), _add(p2, _mul(d2, t))


# ---- Quaternions (paddle orientation) ------------------------------------------
def _q_norm(q):
    n = math.sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]) or 1.0
    return (q[0] / n, q[1] / n, q[2] / n, q[3] / n)


def _q_from_basis(x, y, z):
    """Quaternion of the rotation whose matrix columns are x, y, z (orthonormal)."""
    m00, m01, m02 = x[0], y[0], z[0]
    m10, m11, m12 = x[1], y[1], z[1]
    m20, m21, m22 = x[2], y[2], z[2]
    tr = m00 + m11 + m22
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        q = (0.25 * s, (m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s)
    elif m00 > m11 and m00 > m22:
        s = math.sqrt(1.0 + m00 - m11 - m22) * 2
        q = ((m21 - m12) / s, 0.25 * s, (m01 + m10) / s, (m02 + m20) / s)
    elif m11 > m22:
        s = math.sqrt(1.0 + m11 - m00 - m22) * 2
        q = ((m02 - m20) / s, (m01 + m10) / s, 0.25 * s, (m12 + m21) / s)
    else:
        s = math.sqrt(1.0 + m22 - m00 - m11) * 2
        q = ((m10 - m01) / s, (m02 + m20) / s, (m12 + m21) / s, 0.25 * s)
    return _q_norm(q)


def _q_to_basis(q):
    w, x, y, z = q
    return ((1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)),
            (2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)),
            (2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)))


def _q_slerp(a, b, t):
    d = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
    if d < 0:
        b, d = (-b[0], -b[1], -b[2], -b[3]), -d
    if d > 0.9995:
        return _q_norm(tuple(a[i] + (b[i] - a[i]) * t for i in range(4)))
    th = math.acos(_clamp(d, -1.0, 1.0))
    s = math.sin(th)
    ka, kb = math.sin((1 - t) * th) / s, math.sin(t * th) / s
    return tuple(a[i] * ka + b[i] * kb for i in range(4))


def paddle_quat(normal, handle):
    """Paddle orientation from its forehand normal and handle axis (basis columns: side, handle, normal)."""
    h = _unit(handle, (0.0, 0.0, 1.0))
    n = _sub(normal, _mul(h, _dot(normal, h)))
    n = _unit(n, _unit(_cross(h, (1.0, 0.0, 0.0)), (0.0, 1.0, 0.0)))
    return _q_from_basis(_cross(h, n), h, n)


def paddle_dirs(q):
    """(forehand normal, handle) of a paddle orientation."""
    _, h, n = _q_to_basis(q)
    return n, h


# ---- Springs -------------------------------------------------------------------
class _Spring:
    """Critically damped spring (float)."""

    def __init__(self, x: float, omega: float) -> None:
        self.x, self.v, self.omega = x, 0.0, omega

    def update(self, target: float, dt: float) -> float:
        w = self.omega
        e = math.exp(-w * dt)
        x0 = self.x - target
        tmp = self.v + w * x0
        self.x = target + (x0 + tmp * dt) * e
        self.v = (self.v - tmp * w * dt) * e
        return self.x

    def reset(self, x: float) -> None:
        self.x, self.v = x, 0.0


class _Spring3:
    """Critically damped spring (3-vector)."""

    def __init__(self, x: Vec, omega: float) -> None:
        self.s = [_Spring(c, omega) for c in x]

    @property
    def x(self) -> Vec:
        return (self.s[0].x, self.s[1].x, self.s[2].x)

    @property
    def v(self) -> Vec:
        return (self.s[0].v, self.s[1].v, self.s[2].v)

    def update(self, target: Vec, dt: float) -> Vec:
        return tuple(sp.update(t, dt) for sp, t in zip(self.s, target))

    def reset(self, x: Vec, v: Vec = (0.0, 0.0, 0.0)) -> None:
        for sp, c, vc in zip(self.s, x, v):
            sp.x, sp.v = c, vc


# ---- Body ----------------------------------------------------------------------
class Dims:
    """Segment lengths (metres) of a player of the given height."""

    def __init__(self, height: float) -> None:
        k = height / 1.70
        self.k = k
        self.ankle_h = 0.075 * k          # ankle joint above the floor
        self.shin = 0.42 * k
        self.thigh = 0.43 * k
        self.leg = self.shin + self.thigh
        self.hip_half = 0.095 * k         # hip joints either side of the pelvis
        self.hip_drop = 0.03 * k          # hip joints below the pelvis centre
        self.pelvis_spine = 0.17 * k
        self.spine_chest = 0.19 * k
        self.chest_neck = 0.11 * k
        self.neck_head = 0.14 * k         # neck base -> head centre
        self.head_r = 0.105 * k
        self.shoulder_half = 0.185 * k
        self.shoulder_up = 0.035 * k
        self.upper_arm = 0.285 * k
        self.forearm = 0.255 * k
        self.hand = 0.075 * k             # wrist -> hand centre
        self.foot = 0.155 * k             # ankle -> toe (horizontal)
        self.torso_r = 0.17 * k           # torso capsule (pelvis -> chest) for collisions
        self.stance_half = 0.30 * k       # feet either side of the body centre
        self.pelvis_stand = self.ankle_h + self.leg + self.hip_drop
        self.pelvis_ready = self.pelvis_stand - 0.10 * k
        self.reach = (self.upper_arm + self.forearm) * 0.985


@dataclass
class _Torso:
    pelvis: Vec
    spine: Vec
    chest: Vec
    neck: Vec
    head: Vec
    r_sh: Vec
    l_sh: Vec
    r_hip: Vec
    l_hip: Vec
    up: Vec
    fwd: Vec
    right: Vec


# ---- Strokes --------------------------------------------------------------------
@dataclass(frozen=True)
class StrokeDef:
    """One stroke, authored for a right-hander in stroke coordinates (p = paddle side, b, c).
    Positions: back / finish are offsets from the contact point ("contact") or from the
    neutral chest ("chest"). Faces: (forehand normal, handle axis)."""
    side: str
    back: Vec
    back_rel: str
    finish: Vec
    finish_rel: str
    face_back: tuple
    face_contact: tuple
    face_finish: tuple
    t_back: float
    t_fwd: float
    t_follow: float
    t_recover: float
    yaw: Vec = (0.0, 0.0, 0.0)      # torso yaw at backswing apex / contact / finish (+ = turned left)


def _bh(black_normal, handle):
    """A backhand face: given the black rubber's normal, the forehand normal is its opposite."""
    return (_mul(black_normal, -1.0), handle)


STROKES: dict[str, StrokeDef] = {
    # Forehands: the red rubber faces the ball.
    "fh_drive": StrokeDef(
        "fh", (0.28, -0.36, -0.06), "contact", (-0.10, 0.32, 0.30), "chest",
        ((0.30, 0.93, -0.20), (0.62, -0.25, 0.74)),
        ((-0.10, 0.97, -0.20), (0.55, 0.12, 0.83)),
        ((-0.85, 0.28, -0.45), (0.15, 0.35, 0.92)),
        0.32, 0.15, 0.24, 0.36, (-0.55, -0.10, 0.45)),
    "fh_loop": StrokeDef(
        "fh", (0.26, -0.32, -0.34), "contact", (-0.14, 0.30, 0.36), "chest",
        ((0.20, 0.80, -0.56), (0.70, -0.35, -0.62)),
        ((-0.05, 0.77, -0.63), (0.92, -0.10, 0.36)),
        ((-0.65, 0.20, -0.73), (0.45, 0.30, 0.84)),
        0.36, 0.16, 0.26, 0.38, (-0.65, -0.15, 0.50)),
    "fh_chop": StrokeDef(
        "fh", (0.10, -0.10, 0.40), "contact", (-0.12, 0.14, -0.06), "contact",
        ((-0.10, 0.45, 0.89), (0.62, -0.60, 0.50)),
        ((-0.05, 0.70, 0.71), (0.80, -0.45, 0.40)),
        ((0.00, 0.40, 0.92), (0.62, -0.20, 0.76)),
        0.34, 0.20, 0.24, 0.36, (-0.45, -0.15, 0.10)),
    "fh_push": StrokeDef(
        "fh", (0.05, -0.14, 0.05), "contact", (-0.04, 0.20, -0.04), "contact",
        ((-0.10, 0.62, 0.78), (0.78, 0.40, -0.21)),
        ((-0.10, 0.62, 0.78), (0.80, 0.36, -0.19)),
        ((-0.10, 0.55, 0.83), (0.80, 0.40, -0.17)),
        0.22, 0.16, 0.16, 0.30, (-0.15, -0.05, 0.05)),
    "fh_block": StrokeDef(
        "fh", (0.03, -0.07, 0.00), "contact", (-0.02, 0.09, 0.02), "contact",
        ((-0.15, 0.94, -0.30), (0.60, 0.15, 0.78)),
        ((-0.15, 0.94, -0.30), (0.60, 0.15, 0.78)),
        ((-0.20, 0.93, -0.30), (0.55, 0.20, 0.80)),
        0.16, 0.10, 0.12, 0.26, (-0.10, -0.05, 0.05)),
    # Backhands: played in front of the body; the black rubber faces the ball.
    "bh_drive": StrokeDef(
        "bh", (-0.10, 0.27, -0.26), "chest", (0.30, 0.25, 0.18), "contact",
        _bh((0.15, 0.85, -0.50), (-0.85, 0.15, 0.50)),
        _bh((0.10, 0.96, -0.25), (-0.75, 0.20, 0.63)),
        _bh((0.30, 0.75, -0.59), (-0.20, 0.75, 0.62)),
        0.28, 0.14, 0.20, 0.32, (0.30, 0.12, -0.25)),
    "bh_loop": StrokeDef(
        "bh", (-0.08, 0.31, -0.40), "chest", (0.28, 0.25, 0.34), "contact",
        _bh((0.05, 0.70, -0.71), (-0.60, 0.10, -0.79)),
        _bh((0.05, 0.78, -0.62), (-0.95, 0.10, 0.28)),
        _bh((0.20, 0.55, -0.81), (-0.10, 0.40, 0.91)),
        0.32, 0.15, 0.24, 0.34, (0.40, 0.12, -0.30)),
    "bh_chop": StrokeDef(
        "bh", (-0.22, 0.24, 0.10), "chest", (0.14, 0.14, -0.05), "contact",
        _bh((0.05, 0.45, 0.89), (-0.70, -0.20, 0.68)),
        _bh((0.05, 0.68, 0.73), (-0.85, -0.25, 0.46)),
        _bh((0.00, 0.40, 0.92), (-0.80, 0.10, 0.59)),
        0.32, 0.20, 0.24, 0.34, (0.40, 0.18, -0.10)),
    "bh_push": StrokeDef(
        "bh", (-0.03, -0.13, 0.05), "contact", (0.06, 0.18, -0.04), "contact",
        _bh((0.05, 0.60, 0.80), (-0.75, 0.45, 0.48)),
        _bh((0.05, 0.62, 0.78), (-0.78, 0.42, 0.46)),
        _bh((0.05, 0.55, 0.83), (-0.75, 0.48, 0.45)),
        0.22, 0.16, 0.16, 0.30, (0.15, 0.08, -0.05)),
    "bh_block": StrokeDef(
        "bh", (-0.02, -0.07, 0.00), "contact", (0.04, 0.08, 0.02), "contact",
        _bh((0.10, 0.94, -0.30), (-0.70, 0.20, 0.68)),
        _bh((0.10, 0.94, -0.30), (-0.70, 0.20, 0.68)),
        _bh((0.15, 0.93, -0.30), (-0.65, 0.25, 0.70)),
        0.16, 0.10, 0.12, 0.26, (0.10, 0.05, -0.05)),
    # Others
    "smash": StrokeDef(
        "fh", (0.32, -0.12, 0.42), "chest", (-0.30, 0.42, -0.30), "chest",
        ((-0.10, 0.60, 0.79), (0.30, -0.50, 0.81)),
        ((-0.10, 0.88, -0.46), (0.35, 0.25, 0.90)),
        ((-0.70, 0.20, -0.69), (0.20, 0.70, -0.69)),
        0.42, 0.14, 0.28, 0.42, (-0.70, -0.15, 0.55)),
    "lob": StrokeDef(
        "fh", (0.12, -0.20, -0.26), "contact", (0.05, 0.38, 0.40), "chest",
        ((-0.05, 0.55, 0.83), (0.70, -0.30, 0.65)),
        ((-0.05, 0.50, 0.86), (0.75, 0.00, 0.66)),
        ((0.00, 0.30, 0.95), (0.60, 0.40, 0.69)),
        0.36, 0.24, 0.30, 0.40, (-0.40, -0.10, 0.20)),
    "serve": StrokeDef(
        "fh", (0.20, -0.18, 0.06), "contact", (-0.28, 0.16, -0.04), "contact",
        ((-0.55, 0.35, 0.76), (0.75, 0.30, 0.59)),
        ((-0.50, 0.45, 0.74), (0.78, 0.35, 0.52)),
        ((-0.40, 0.40, 0.82), (0.80, 0.45, 0.39)),
        0.36, 0.16, 0.20, 0.36, (-0.30, -0.10, 0.25)),
}

# Rest poses (stroke coordinates): position and (forehand normal, handle).
READY_FH = ((0.20, 0.36, TABLE_C + 0.10), ((-0.30, 0.95, -0.08), (0.30, 0.15, 0.94)))
READY_BH = ((-0.04, 0.38, TABLE_C + 0.12), _bh((0.10, 0.97, -0.15), (-0.75, 0.20, 0.63)))
READY_SERVE = ((0.27, 0.24, TABLE_C + 0.04), ((-0.45, 0.35, 0.82), (0.78, 0.35, 0.52)))
REST_IDLE = ((0.28, 0.10, TABLE_C - 0.15), ((-1.00, 0.10, 0.00), (0.05, 0.25, -0.97)))
REST_LOST = ((0.28, 0.08, TABLE_C - 0.22), ((-1.00, 0.05, 0.10), (0.02, 0.10, -0.99)))
REST_WON = ((0.34, 0.22, TABLE_C + 0.28), ((-0.20, 0.90, 0.30), (0.30, 0.10, 0.95)))
READY_YAW = {"fh": -0.04, "bh": 0.10}

# The same stroke on the other wing, for balls a pivot step cannot bring round.
OTHER_WING = {"fh_drive": "bh_drive", "fh_loop": "bh_loop", "fh_chop": "bh_chop", "fh_push": "bh_push",
              "fh_block": "bh_block", "smash": "bh_drive", "lob": "bh_chop",
              "bh_drive": "fh_drive", "bh_loop": "fh_loop", "bh_chop": "fh_chop", "bh_push": "fh_push",
              "bh_block": "fh_block"}
FAR_BACKHAND, FAR_FOREHAND = -0.34, 0.50     # contact (stroke coords, p) beyond which the wing switches


@dataclass
class _Active:
    plan: StrokePlan
    sd: StrokeDef
    tc: float
    t_start: float
    t_apex: float          # end of the backswing = start of the forward swing
    t_fwd: float
    t_follow: float
    t_recover: float
    power: float
    started: bool = False
    p_start: Vec | None = None
    q_start: tuple | None = None
    v_start: Vec = (0.0, 0.0, 0.0)
    p_back: Vec | None = None        # frozen when the forward swing starts
    p_contact: Vec | None = None     # frozen at contact
    p_finish: Vec | None = None      # frozen at contact
    m_out: Vec | None = None
    last_contact: Vec | None = None
    q_back: tuple | None = None
    q_contact: tuple | None = None
    q_finish: tuple | None = None
    yaw_start: float = 0.0


@dataclass
class _Foot:
    x: float
    y: float
    yaw: float                       # local yaw of the foot (radians, + = turned left)
    planted: bool = True
    t0: float = 0.0
    dur: float = 0.0
    sx: float = 0.0
    sy: float = 0.0
    ex: float = 0.0
    ey: float = 0.0
    syaw: float = 0.0
    eyaw: float = 0.0
    lift: float = 0.0                # current lift above the floor
    lift_max: float = 0.0
    hop: bool = False


class Animator:
    """Poses one player every frame. side: "player" or "bot" (bookkeeping only; the
    frame comes from AnimInput.facing / base_y). hand_sign: +1 right-handed."""

    ANGLES = [math.radians(a) for a in (0, 20, -20, 40, -40, 60, -60, 80, -80, 105, -105, 130, -130, 160, -160)]

    def __init__(self, side: str, hand_sign: float, height: float = 1.70) -> None:
        self.side = side
        self.s = 1.0 if hand_sign >= 0 else -1.0
        self.d = Dims(height)
        d = self.d
        self.facing = 1.0
        self.ox = self.oy = 0.0
        self.t_last: float | None = None
        self.mode = "rally"
        self.mode_t0 = 0.0
        self.active: _Active | None = None
        # paddle state (local)
        p0, f0 = self._rest(READY_FH)
        self.ready_spring = _Spring3(p0, 13.0)
        self.paddle_c = p0
        self.paddle_q = f0
        self.paddle_v = (0.0, 0.0, 0.0)
        # torso
        self.yaw = _Spring(0.0, 24.0)
        self.lean = _Spring(0.32, 14.0)
        self.side_lean = _Spring(0.0, 12.0)
        self.shift = _Spring(0.0, 12.0)           # weight shift (lateral)
        self.crouch = _Spring(d.pelvis_ready, 10.0)
        self.lunge_a = _Spring(0.0, 18.0)         # lunge towards a ball out of reach (sideways / forward)
        self.lunge_b = _Spring(0.0, 18.0)
        self.knee_drop = _Spring(0.0, 14.0)       # extra knee bend to reach low balls
        self.pivot = _Spring(0.0, 11.0)           # footwork that puts the ball on the stroke's side
        self.extra_prev = (0.0, 0.0, 0.0)         # last instant correction (rate-limited)
        self.head_down = _Spring(0.0, 8.0)
        self.free_target = _Spring3((0.0, 0.0, 0.0), 12.0)
        self.free_init = False
        self.head_dir = _Spring3((0.0, 1.0, -0.2), 12.0)
        self.feet: list[_Foot] | None = None      # [left, right]
        self.prev_ball: Vec | None = None
        self.ball_vb = 0.0
        self.hop_until = -1.0
        self.serve_hand: Vec | None = None
        self.toss_t: float | None = None
        self.prev_serve: Vec | None = None
        self.contact_mem: tuple[float, Vec] | None = None
        # for tests and debugging
        self.debug: dict = {}

    # ---- frames ------------------------------------------------------------------
    def _to_local(self, p: Vec) -> Vec:
        f = self.facing
        return ((p[0] - self.ox) * f, (p[1] - self.oy) * f, p[2] - FLOOR)

    def _dir_to_local(self, v: Vec) -> Vec:
        f = self.facing
        return (v[0] * f, v[1] * f, v[2])

    def _to_world(self, p: Vec) -> Vec:
        f = self.facing
        return (self.ox + p[0] * f, self.oy + p[1] * f, p[2] + FLOOR)

    def _dir_to_world(self, v: Vec) -> Vec:
        f = self.facing
        return (v[0] * f, v[1] * f, v[2])

    def _sc(self, v: Vec) -> Vec:
        """Stroke coordinates (p = paddle side) -> local."""
        return (v[0] * self.s, v[1], v[2])

    def _rest(self, pose) -> tuple[Vec, tuple]:
        (pos, (n, h)) = pose
        return self._sc(pos), paddle_quat(self._sc(n), self._sc(h))

    def _chest_neutral(self) -> Vec:
        d = self.d
        L = d.pelvis_spine + d.spine_chest
        return (0.0, 0.02 + L * math.sin(0.32), d.pelvis_ready + L * math.cos(0.32))

    # ---- main --------------------------------------------------------------------
    def update(self, inp: AnimInput) -> Skeleton:
        now = inp.now
        if self.t_last is not None and now < self.t_last - 0.5:
            self.__init__(self.side, self.s, self.d.k * 1.70)       # time went back: start over
        dt = _clamp(inp.dt if inp.dt > 0 else (now - self.t_last if self.t_last is not None else 1 / 60),
                    1e-4, 0.1)
        self.t_last = now
        self.facing = 1.0 if inp.facing >= 0 else -1.0
        self.s = 1.0 if inp.hand >= 0 else -1.0
        self.ox, self.oy = inp.body_x, inp.base_y
        if inp.mode != self.mode:
            self.mode, self.mode_t0 = inp.mode, now
        d = self.d
        ball = self._to_local(inp.ball)
        if self.prev_ball is not None:
            vb = (ball[1] - self.prev_ball[1]) / dt
            # Split step: the opponent just hit (the ball turned towards us far away).
            if self.ball_vb > 0.5 and vb < -0.5 and ball[1] > 1.6 and self.mode == "rally" and self.active is None:
                self.hop_until = now + 0.15
            self.ball_vb = vb
        self.prev_ball = ball
        if self.feet is None:
            self._init_feet(now)
        b_table = abs(inp.base_y - (0.0 if self.facing > 0 else ph.TABLE_L))

        # 1. Where the paddle should be (local) and how it is turned.
        center, q, info = self._paddle_target(inp, now, dt, ball)
        center = self._table_guard(center, b_table)

        # 2. Torso targets from the paddle.
        cn = self._chest_neutral()
        pp = _sub(center, cn)
        if "yaw" in info:
            yaw_t = info["yaw"]
        else:
            # From where the paddle is: forehand side / backhand side each with its own neutral.
            n_loc, _ = paddle_dirs(q)
            bh = n_loc[1] < -0.2
            theta = math.atan2(pp[0] * self.s, max(-0.6, pp[1]))
            th0, gain = (-0.10, 0.40) if bh else (0.70, 0.55)
            yaw_t = _clamp(-self.s * gain * (theta - th0), -1.0, 1.0)
        low = _clamp((TABLE_C + 0.12 - center[2]) / 0.40, 0.0, 1.0) * _clamp((pp[1] - 0.06) / 0.22, 0.0, 1.0)
        high = _clamp((center[2] - (TABLE_C + 0.45)) / 0.50, 0.0, 1.0)
        lean_t = 0.32 + 0.30 * low - 0.22 * high
        crouch_t = d.pelvis_ready - 0.10 * d.k * low + 0.05 * d.k * high
        shift_t = -0.11 * d.k * (yaw_t / 0.6) * 0.8      # weight follows the turn (already mirrored)
        side_t = _clamp(0.35 * (center[0] - self.s * 0.25), -0.22, 0.22) * 0.6
        if self.mode == "point_lost":
            lean_t += 0.25
            crouch_t = d.pelvis_stand - 0.04 * d.k
            yaw_t *= 0.3
        elif self.mode == "point_won":
            age = now - self.mode_t0
            crouch_t = d.pelvis_stand - 0.06 * d.k + 0.035 * d.k * abs(math.sin(age * 8.0)) * (age < 1.0)
            lean_t = 0.12
        elif self.mode == "idle":
            crouch_t = d.pelvis_stand - 0.03 * d.k
            lean_t = 0.10
        elif self.mode == "serve_wait":
            lean_t = 0.36
        yaw = self.yaw.update(yaw_t, dt)
        lean = self.lean.update(lean_t, dt)
        side_lean = self.side_lean.update(side_t, dt)
        shift = self.shift.update(shift_t, dt)
        fore = 0.0
        crouch = self.crouch.update(crouch_t, dt)

        # 3. Feet (footwork), in the world so planted feet never slide.
        piv = self.pivot.update(self._pivot_target(), dt)
        shift += piv
        va = inp.body_vx * self.facing
        self._footwork(now, dt, va)
        feet_l = [self._foot_local(f) for f in self.feet]

        # 4. Pelvis, with a lunge when the paddle is out of reach, kept within the legs' reach.
        head_down = self.head_down.update(info.get("head_down", 0.0), dt)
        need_min, _, _ = self._fit(center, q, (0.0, 0.0), shift, fore, crouch, yaw, lean, side_lean, head_down, feet_l)
        a = self.active
        if a is not None and now < a.tc and "kind" in info:
            # Footwork ahead of the ball: in the last half second the body moves into the posture
            # the contact will need, so nothing has to be corrected at the last moment.
            if a.q_contact is None:
                self._faces(a)
            need_c, _, _ = self._fit(self._contact_local(a), a.q_contact, (0.0, 0.0), shift, fore, crouch,
                                     self._yaw(a, 1), lean, side_lean, head_down, feet_l)
            w = _smooth((now - (a.tc - 0.55)) / 0.45)
            need_min = tuple(m + (c - m) * w for m, c in zip(need_min, need_c))
        base = (self.lunge_a.update(need_min[0], dt), self.lunge_b.update(need_min[1], dt))
        crouch = self.knee_drop.update(need_min[2], dt) + crouch
        target_c = center
        extra, torso, center = self._fit(center, q, base, shift, fore, crouch, yaw, lean, side_lean, head_down,
                                         feet_l)
        fast = info.get("phase") in ("back", "forward")
        lim = ((3.0 if fast else 1.6) * dt, (3.0 if fast else 1.6) * dt, (2.0 if fast else 1.2) * dt)
        ex = tuple(_clamp(e, pe - l, pe + l) for e, pe, l in zip(extra, self.extra_prev, lim))
        if any(abs(a - b) > 1e-9 for a, b in zip(ex, extra)):
            # The correction would jump: take part of it now (the paddle may then sit a little off).
            pel_xy = (shift + base[0] + ex[0], 0.02 + fore + base[1] + ex[1])
            pel_c = self._pelvis_height(pel_xy, crouch + ex[2], yaw, feet_l)
            torso = self._torso((pel_xy[0], pel_xy[1], pel_c), yaw, lean, side_lean, head_down)
            center = self._push_out(target_c, q, torso)
        self.extra_prev = ex
        pelvis = torso.pelvis
        self.debug["lunge"] = (base[0] + ex[0], base[1] + ex[1], ex[2])

        # 5. Arms.
        sh = torso.r_sh if self.s > 0 else torso.l_sh
        hand, wrist = self._grip(center, q, sh)
        elbow, wrist2, reached = self._arm_ik(sh, wrist, self._paddle_pole(torso, hand), torso)
        delta = _sub(wrist2, wrist)
        if _dot(delta, delta) > 0.0:
            # The arm could not quite reach (even after the lunge): the paddle moves with the hand,
            # so the grip stays rigid and no bone stretches.
            center, hand, wrist = _add(center, delta), _add(hand, delta), wrist2
        # Last safety net (only ever needed for odd requests): keep the forearm and hand clear.
        pole = self._paddle_pole(torso, hand)
        for _ in range(3):
            c_fore = self._clearance(elbow, wrist, torso)
            c_hand = self._clearance(wrist, hand, torso)
            worst = min(c_fore, c_hand)
            if worst >= 0.021:
                break
            seg = (elbow, wrist) if c_fore <= c_hand else (wrist, hand)
            c1, c2 = segment_closest(seg[0], seg[1], torso.pelvis, torso.chest)
            mv = _mul(_unit((c1[0] - c2[0], c1[1] - c2[1], 0.0), torso.fwd), 0.023 - worst)
            center, hand, wrist = _add(center, mv), _add(hand, mv), _add(wrist, mv)
            elbow, wrist2, _ = self._arm_ik(sh, wrist, pole, torso)
            delta = _sub(wrist2, wrist)
            center, hand, wrist = _add(center, delta), _add(hand, delta), wrist2
        self.debug["reached"] = reached
        osh = torso.l_sh if self.s > 0 else torso.r_sh
        f_target = self._free_target(inp, now, dt, torso, ball, info)
        f_elbow, f_wrist, f_hand = self._free_arm(osh, f_target, torso)

        # 6. Legs.
        hips = (torso.l_hip, torso.r_hip)
        knees, ankles, toes = [], [], []
        for i, (hip, fl) in enumerate(zip(hips, feet_l)):
            side = -1.0 if i == 0 else 1.0
            ankle = (fl[0], fl[1], d.ankle_h + self.feet[i].lift)
            pole = _unit((side * 0.28, 1.0, 0.05))
            knee, ankle2, _ = self._two_bone(hip, ankle, d.thigh, d.shin, pole)
            yaw_f = self.feet[i].yaw
            fd = (-math.sin(yaw_f), math.cos(yaw_f), 0.0)
            toe = (ankle2[0] + fd[0] * d.foot, ankle2[1] + fd[1] * d.foot,
                   max(0.02, ankle2[2] - 0.055 * d.k))
            knees.append(knee)
            ankles.append(ankle2)
            toes.append(toe)

        # 7. Head direction.
        if self.mode == "point_lost":
            hd_t = _unit(_add(_mul(torso.fwd, 0.5), (0.0, 0.0, -0.85)))
        elif self.mode == "point_won":
            hd_t = _unit(_add(torso.fwd, (0.0, 0.0, 0.25)))
        else:
            hd_t = _unit(_sub(ball, torso.head), torso.fwd)
            if hd_t[1] < -0.2:            # never look straight behind
                hd_t = _unit((hd_t[0], -0.2, hd_t[2]))
        hd = _unit(self.head_dir.update(hd_t, dt), torso.fwd)

        # 8. Bookkeeping and output.
        self.paddle_v = _mul(_sub(center, self.paddle_c), 1.0 / dt)
        self.paddle_c, self.paddle_q = center, q
        if info.get("stroke") or info.get("live"):
            self.ready_spring.reset(center, self.paddle_v)
        n, h = paddle_dirs(q)
        L = {
            "pelvis": pelvis, "spine": torso.spine, "chest": torso.chest, "neck": torso.neck, "head": torso.head,
            "l_hip": torso.l_hip, "r_hip": torso.r_hip,
            "l_knee": knees[0], "r_knee": knees[1], "l_ankle": ankles[0], "r_ankle": ankles[1],
            "l_toe": toes[0], "r_toe": toes[1],
            "l_shoulder": torso.l_sh, "r_shoulder": torso.r_sh,
        }
        pk, fk = ("r", "l") if self.s > 0 else ("l", "r")
        L[pk + "_elbow"], L[pk + "_wrist"], L[pk + "_hand"] = elbow, wrist, hand
        L[fk + "_elbow"], L[fk + "_wrist"], L[fk + "_hand"] = f_elbow, f_wrist, f_hand
        joints = {k: self._to_world(v) for k, v in L.items()}
        fwd_h = _unit((torso.fwd[0], torso.fwd[1], 0.0), (0.0, 1.0, 0.0))
        self.debug.update(local=L, torso=torso, paddle_local=(center, n, h), planted=[f.planted for f in self.feet])
        return Skeleton(joints, self._dir_to_world(fwd_h), self._dir_to_world(hd),
                        PaddlePose(self._to_world(center), self._dir_to_world(n), self._dir_to_world(h)),
                        pk)

    # ---- paddle targets ----------------------------------------------------------
    def _paddle_target(self, inp: AnimInput, now: float, dt: float, ball: Vec):
        info: dict = {}
        if self.mode == "point_lost":
            info["head_down"] = 0.35
        if inp.live is not None and self.mode in ("rally", "serve_wait"):
            self.active = None
            info["live"] = True
            return self._live_target(inp, now, dt) + (info,)
        plan = inp.stroke
        if plan is not None and plan.kind in STROKES and self.mode in ("rally", "serve_wait"):
            self._accept(plan, now)
        if self.active is not None:
            side, kind = self.active.sd.side, self.active.plan.kind
            res = self._eval_stroke(now)
            if res is not None:
                info["stroke"] = side
                info["kind"] = kind
                info["phase"] = res[2]
                info["yaw"] = res[3]
                return res[0], res[1], info
        pos, q = self._mode_pose(inp, now, ball)
        c = self.ready_spring.update(pos, dt)
        qq = _q_slerp(self.paddle_q, q, 1.0 - math.exp(-dt * 13.0))
        return c, qq, info

    def _mode_pose(self, inp: AnimInput, now: float, ball: Vec):
        m = self.mode
        if m == "idle":
            return self._rest(REST_IDLE)
        if m == "point_lost":
            return self._rest(REST_LOST)
        if m == "point_won":
            return self._rest(REST_WON)
        if m == "serve_wait" and inp.serve_ball is not None:
            return self._rest(READY_SERVE)
        # Rally: lean towards the side of the coming ball.
        side = "fh"
        con = inp.contact
        if con is not None:
            cl = self._to_local(con[1])
            if (cl[0] * self.s) < -0.02:
                side = "bh"
        elif self.active is not None and self.active.sd.side == "bh" and not self.active.started:
            side = "bh"
        return self._rest(READY_BH if side == "bh" else READY_FH)

    def _live_target(self, inp: AnimInput, now: float, dt: float):
        live = inp.live
        rest, _ = self._rest(READY_FH)
        center = _add(rest, self._dir_to_local(live.disp))
        q = paddle_quat(self._dir_to_local(live.normal), self._dir_to_local(live.handle))
        if inp.contact is not None:
            self.contact_mem = inp.contact
        if self.contact_mem is not None:
            tc, cpos = self.contact_mem
            cl = self._to_local(cpos)
            if now <= tc:
                w = _smooth((now - (tc - MAGNET_IN)) / MAGNET_IN)
            else:
                w = 1.0 - _smooth((now - tc) / MAGNET_OUT)
                if now > tc + MAGNET_OUT:
                    self.contact_mem = None
                    w = 0.0
            if w > 0:
                center = _lerp(center, cl, w)
        return center, q

    def _wing(self, plan: StrokePlan) -> StrokePlan:
        """A forehand asked for far on the backhand side (or a backhand far out on the forehand
        side) is played on the other wing, as a player would."""
        if plan.kind == "serve" or plan.kind not in OTHER_WING:
            return plan
        cl = self._to_local(plan.contact_pos)
        p = cl[0] * self.s
        high = cl[2] > TABLE_C + 0.40
        side = STROKES[plan.kind].side
        if (side == "fh" and p < FAR_BACKHAND) or (side == "bh" and (p > FAR_FOREHAND or (high and p > 0.12))):
            return StrokePlan(OTHER_WING[plan.kind], plan.contact_time, plan.contact_pos, plan.power, plan.start_time)
        return plan

    def _accept(self, plan: StrokePlan, now: float) -> None:
        plan = self._wing(plan)
        a = self.active
        if a is not None and abs(a.tc - plan.contact_time) < 0.06 and a.plan.kind == plan.kind:
            a.plan = plan
            if now < a.tc and plan.contact_time > now:
                a.tc = plan.contact_time
                if a.p_back is None:                # backswing: move the apex with the contact
                    a.t_apex = max(a.t_start, a.tc - a.t_fwd)
                else:                               # forward swing: stretch or squeeze what is left
                    a.t_fwd = max(0.03, a.tc - a.t_apex)
            return
        sd = STROKES[plan.kind]
        p = _clamp(plan.power, 0.0, 1.0)
        t_fwd = sd.t_fwd * (1.12 - 0.25 * p)
        t_back = sd.t_back * (1.0 - 0.10 * p)
        tc = plan.contact_time
        t_start = plan.start_time if plan.start_time is not None else tc - t_fwd - t_back
        if t_start < now:
            # Late: the stroke begins now, squeezed into the time that is left.
            avail = tc - now
            if avail < t_fwd + 0.06:
                t_fwd = max(0.03, avail * 0.7)
            t_start = now
        t_apex = max(t_start, tc - t_fwd)
        fwd = tc - t_apex if tc - t_apex > 1e-3 else max(1e-3, t_fwd)
        self.active = _Active(plan, sd, tc, t_start, t_apex, fwd, sd.t_follow, sd.t_recover, p)

    def _contact_local(self, a: _Active) -> Vec:
        return self._to_local(a.plan.contact_pos)

    def _key(self, a: _Active, which: str, contact: Vec) -> Vec:
        sd = a.sd
        if which == "back":
            off, rel, k = sd.back, sd.back_rel, 0.70 + 0.60 * a.power
        else:
            off, rel, k = sd.finish, sd.finish_rel, 0.80 + 0.40 * a.power
        off = self._sc(off)
        cn = self._chest_neutral()
        if rel == "contact":
            pos = _add(contact, _mul(off, k))
        else:
            pos = _add(cn, _mul(off, 0.9 + 0.2 * (k - 0.8) / 0.4 * 0.5))
        if which == "back" and sd.side == "bh":
            # A backhand swings in front of the body: never pull the paddle back onto the chest.
            pos = (pos[0], max(pos[1], cn[1] + 0.28 * self.d.k), pos[2])
        return pos

    def _faces(self, a: _Active) -> None:
        sd = a.sd
        a.q_back = paddle_quat(self._sc(sd.face_back[0]), self._sc(sd.face_back[1]))
        n_c, h_c = sd.face_contact
        c_height = self._to_local(a.plan.contact_pos)[2]
        w_low = _clamp((TABLE_C + 0.22 - c_height) / 0.22, 0.0, 1.0)
        if w_low > 0 and a.plan.kind not in ("smash", "serve"):
            # Keep the face, turn the handle towards the side (tip out) for a low ball.
            side = 1.0 if sd.side == "fh" else -1.0
            h_low = (0.95 * side, -0.05, 0.30)
            h_c = _unit(_lerp(h_c, h_low, w_low * 0.8))
        a.q_contact = paddle_quat(self._sc(n_c), self._sc(h_c))
        a.q_finish = paddle_quat(self._sc(sd.face_finish[0]), self._sc(sd.face_finish[1]))

    def _eval_stroke(self, now: float):
        """(center, quaternion, phase) along the active stroke, or None when waiting / done."""
        a = self.active
        if now < a.t_start:
            return None
        if not a.started:
            a.started = True
            a.p_start, a.q_start, a.v_start = self.paddle_c, self.paddle_q, self.paddle_v
            a.yaw_start = self.yaw.x
            self._faces(a)
            if a.t_apex <= a.t_start + 1e-6:
                a.p_back = a.p_start            # no time for a backswing: swing from here
                a.q_back = a.q_start
        tc = a.tc
        if now <= tc:
            contact = self._contact_local(a)
            a.last_contact = contact
        else:
            contact = a.last_contact if a.last_contact is not None else self._contact_local(a)
        if now < a.t_apex:
            pb = self._key(a, "back", contact)
            dur = a.t_apex - a.t_start
            u = (now - a.t_start) / dur
            m0 = _mul(a.v_start, dur * 0.5)
            pos = _hermite(a.p_start, pb, m0, (0.0, 0.0, 0.0), _clamp(u, 0, 1))
            q = _q_slerp(a.q_start, a.q_back, _smooth(u))
            yaw = a.yaw_start + (self._yaw(a, 0) - a.yaw_start) * _smooth(u)
            return pos, q, "back", yaw
        if a.p_back is None:
            a.p_back = self._key(a, "back", contact)
        if now <= tc:
            pf = self._key(a, "finish", contact)
            pb = a.p_back
            m_in, _ = self._contact_tangents(a, pb, contact, pf)
            u = _clamp((now - a.t_apex) / a.t_fwd, 0.0, 1.0)
            pos = _hermite(pb, contact, (0.0, 0.0, 0.0), _mul(m_in, a.t_fwd), u)
            q = _q_slerp(a.q_back, a.q_contact, u * u)
            if now >= tc - 1e-9:
                pos = contact
            yaw = self._yaw(a, 0) + (self._yaw(a, 1) - self._yaw(a, 0)) * u * u
            return pos, q, "forward", yaw
        if a.p_back is None:
            a.p_back = a.p_start
        if a.p_contact is None:
            a.p_contact = contact
            a.p_finish = self._key(a, "finish", contact)
            _, a.m_out = self._contact_tangents(a, a.p_back, contact, a.p_finish)
        t1 = tc + a.t_follow
        if now <= t1:
            u = (now - tc) / a.t_follow
            pos = _hermite(a.p_contact, a.p_finish, _mul(a.m_out, a.t_follow), (0.0, 0.0, 0.0), u)
            ease = 1.0 - (1.0 - u) ** 2
            q = _q_slerp(a.q_contact, a.q_finish, ease)
            yaw = self._yaw(a, 1) + (self._yaw(a, 2) - self._yaw(a, 1)) * ease
            return pos, q, "follow", yaw
        t2 = t1 + a.t_recover
        if now <= t2:
            u = (now - t1) / a.t_recover
            rp, rq = self._rest(READY_FH)
            pos = _hermite(a.p_finish, rp, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), u)
            q = _q_slerp(a.q_finish, rq, _smooth(u))
            yaw = self._yaw(a, 2) + (self.s * READY_YAW["fh"] - self._yaw(a, 2)) * _smooth(u)
            return pos, q, "recover", yaw
        self.active = None
        return None

    def _yaw(self, a: _Active, i: int) -> float:
        """Torso yaw keyframe i (0 backswing, 1 contact, 2 finish), mirrored for left-handers;
        a bigger swing turns a little more."""
        return self.s * a.sd.yaw[i] * (0.85 + 0.3 * a.power)

    def _contact_tangents(self, a: _Active, pb: Vec, pc: Vec, pf: Vec):
        d_in = _sub(pc, pb)
        d_out = _sub(pf, pc)
        L_in = _len(d_in)
        direction = _unit(_add(_mul(d_in, 1.0 / a.t_fwd), _mul(d_out, 0.5 / a.t_follow)), _unit(d_in))
        speed_in = 2.0 * L_in / a.t_fwd
        speed_out = min(speed_in, 1.6 * _len(d_out) / a.t_follow)
        return _mul(direction, speed_in), _mul(direction, speed_out)

    def _table_guard(self, c: Vec, b_table: float) -> Vec:
        """Keep the blade out of the table: low and past the end line is not allowed."""
        if c[2] < TABLE_C + 0.12 and c[1] > b_table - 0.12:
            return (c[0], b_table - 0.12, c[2])
        return c

    # ---- body ------------------------------------------------------------------------
    def _torso(self, pelvis: Vec, yaw: float, lean: float, side_lean: float, head_down: float) -> _Torso:
        d = self.d
        cy, sy = math.cos(yaw), math.sin(yaw)

        def rot(v):
            return (v[0] * cy - v[1] * sy, v[0] * sy + v[1] * cy, v[2])

        up = _unit(rot((math.sin(side_lean), math.sin(lean), math.cos(lean) * math.cos(side_lean))))
        fwd = rot((0.0, math.cos(lean), -math.sin(lean)))
        fwd = _unit(_sub(fwd, _mul(up, _dot(fwd, up))))
        right = _cross(fwd, up)
        spine = _add(pelvis, _mul(up, d.pelvis_spine))
        up2 = _unit(_add(up, _mul(fwd, 0.10)))
        chest = _add(spine, _mul(up2, d.spine_chest))
        neck = _add(chest, _mul(_unit(_add(up2, _mul(fwd, 0.05))), d.chest_neck))
        hu = _unit(_add(_lerp(up2, (0.0, 0.0, 1.0), 0.55), _mul(fwd, 0.10 + head_down)))
        head = _add(neck, _mul(hu, d.neck_head))
        r_sh = _add(_add(chest, _mul(right, d.shoulder_half)), _mul(up2, d.shoulder_up))
        l_sh = _add(_sub(chest, _mul(right, d.shoulder_half)), _mul(up2, d.shoulder_up))
        hy = yaw * 0.45
        hr = (math.cos(hy), math.sin(hy), 0.0)
        drop = (0.0, 0.0, -d.hip_drop)
        r_hip = _add(_add(pelvis, _mul(hr, d.hip_half)), drop)
        l_hip = _add(_sub(pelvis, _mul(hr, d.hip_half)), drop)
        return _Torso(pelvis, spine, chest, neck, head, r_sh, l_sh, r_hip, l_hip, up2, fwd, right)

    def _fit(self, center, q, base, shift, fore, crouch, yaw, lean, side_lean, head_down, feet_l):
        """Extra pelvis offset (a, b) beyond `base` that brings the paddle within the arm's reach and
        leaves room for the paddle and the forearm in front of the body. The body moves rather than
        the paddle; only if that is not enough is the paddle moved. Returns (extra, torso, centre)."""
        d = self.d
        extra = (0.0, 0.0, 0.0)
        torso = None
        target = center

        def bump(e, v, k, down=0.0):
            return (_clamp(e[0] + v[0] * k, -0.42, 0.42), _clamp(e[1] + v[1] * k, -0.30, 0.32),
                    _clamp(e[2] + down, -0.24 * d.k, 0.0))

        for it in range(12):
            body_ok = it < 9
            pel_xy = (shift + base[0] + extra[0], 0.02 + fore + base[1] + extra[1])
            pel_c = self._pelvis_height(pel_xy, crouch + extra[2], yaw, feet_l)
            torso = self._torso((pel_xy[0], pel_xy[1], pel_c), yaw, lean, side_lean, head_down)
            center = self._push_out(target, q, torso)
            moved = _sub(center, target)
            if moved[0] * moved[0] + moved[1] * moved[1] > 1e-6 and body_ok:
                extra = bump(extra, moved, -1.2)     # make room by stepping the body back
                continue
            target = center
            sh = torso.r_sh if self.s > 0 else torso.l_sh
            hand, wrist = self._grip(center, q, sh)
            dist = _len(_sub(wrist, sh))
            if dist > d.reach:
                gap = _mul(_unit(_sub(wrist, sh)), dist - d.reach + 0.004)
                if body_ok:
                    if gap[2] < 0 and extra[2] > -0.24 * d.k + 1e-6:
                        extra = bump(extra, gap, 0.5, gap[2] * 1.1)   # bend the knees for a low ball
                    else:
                        extra = bump(extra, gap, 1.0)                  # lunge towards the ball
                else:
                    target = _sub(target, gap)       # reach and room disagree: bring the paddle in
                continue
            elbow, w2, _ = self._arm_ik(sh, wrist, self._paddle_pole(torso, hand), torso)
            c_fore = self._clearance(elbow, w2, torso)
            if c_fore < CLEAR + 0.004:
                c1, c2 = segment_closest(elbow, w2, torso.pelvis, torso.chest)
                out = _unit((c1[0] - c2[0], c1[1] - c2[1], 0.0), torso.fwd)
                amt = CLEAR + 0.008 - c_fore
                if body_ok:
                    extra = bump(extra, out, -amt * 1.3)
                else:
                    target = _add(target, _mul(out, amt))
                continue
            break
        return extra, torso, center

    def _pelvis_height(self, pel_xy, want: float, yaw: float, feet_l) -> float:
        """The wanted pelvis height, lowered if a planted foot would be out of the leg's reach."""
        d = self.d
        hy = yaw * 0.45
        hr = (math.cos(hy), math.sin(hy))
        h = want
        for i, fl in enumerate(feet_l):
            side = -1.0 if i == 0 else 1.0
            hx, hyy = pel_xy[0] + side * hr[0] * d.hip_half, pel_xy[1] + side * hr[1] * d.hip_half
            horiz = math.hypot(fl[0] - hx, fl[1] - hyy)
            reach = d.leg * 0.995
            ankle_c = d.ankle_h + self.feet[i].lift
            if horiz < reach:
                h = min(h, ankle_c + math.sqrt(reach * reach - horiz * horiz) + d.hip_drop)
        return h

    # ---- feet --------------------------------------------------------------------
    def _desired_foot(self, i: int, va: float) -> tuple[float, float, float]:
        """Desired local (a, b, yaw) of foot i (0 left, 1 right)."""
        d = self.d
        side = -1.0 if i == 0 else 1.0
        paddle_side = side * self.s > 0
        b = -0.07 * d.k if paddle_side else 0.05 * d.k
        yaw = 0.22 if i == 0 else -0.22
        return side * d.stance_half + self.pivot.x + 0.5 * self.lunge_a.x, b + 0.4 * self.lunge_b.x, yaw

    def _pivot_target(self) -> float:
        """Sideways body offset (local a) that puts the coming contact on the stroke's side:
        a forehand wants the ball out to the paddle side, a backhand in front of the body."""
        a = self.active
        if a is None:
            return 0.0
        p = self._to_local(a.plan.contact_pos)[0] * self.s
        if a.plan.kind == "serve":
            off = min(0.0, p - 0.18) + max(0.0, p - 0.60)
        elif a.sd.side == "fh":
            off = min(0.0, p - 0.24) + max(0.0, p - 0.70)
        else:
            off = max(0.0, p + 0.08) + min(0.0, p + 0.30)
        return _clamp(off, -0.70, 0.70) * self.s

    def _init_feet(self, now: float) -> None:
        self.feet = []
        for i in range(2):
            a, b, yaw = self._desired_foot(i, 0.0)
            wx, wy, _ = self._to_world((a, b, 0.0))
            self.feet.append(_Foot(wx, wy, yaw))

    def _foot_local(self, f: _Foot) -> Vec:
        return self._to_local((f.x, f.y, FLOOR))

    def _footwork(self, now: float, dt: float, va: float) -> None:
        d = self.d
        speed = abs(va)
        # Advance swinging feet.
        for f in self.feet:
            if not f.planted:
                u = (now - f.t0) / f.dur if f.dur > 0 else 1.0
                if u >= 1.0:
                    f.x, f.y, f.yaw, f.lift, f.planted, f.hop = f.ex, f.ey, f.eyaw, 0.0, True, False
                else:
                    k = _smooth(u)
                    f.x = f.sx + (f.ex - f.sx) * k
                    f.y = f.sy + (f.ey - f.sy) * k
                    f.yaw = f.syaw + (f.eyaw - f.syaw) * k
                    f.lift = f.lift_max * math.sin(math.pi * u)
        # Split step: a tiny hop on the spot.
        if now < self.hop_until and all(f.planted for f in self.feet):
            for f in self.feet:
                f.planted, f.hop, f.t0, f.dur = False, True, now, 0.14
                f.sx, f.sy, f.ex, f.ey, f.syaw, f.eyaw = f.x, f.y, f.x, f.y, f.yaw, f.yaw
                f.lift_max = 0.022 * d.k
            self.hop_until = -1.0
        # Start steps.
        order = [1, 0] if va > 0.05 else [0, 1]
        dur = _clamp(0.21 - 0.03 * speed, 0.11, 0.21)
        lead = va * dur * 0.75
        for i in order:
            f = self.feet[i]
            if not f.planted:
                continue
            o = self.feet[1 - i]
            a, b, yaw = self._desired_foot(i, va)
            tx, ty, _ = self._to_world((a + lead, b, 0.0))
            fl = self._foot_local(f)
            err = math.hypot(fl[0] - (a + lead * 0.5), fl[1] - b)
            hip_a = (-1.0 if i == 0 else 1.0) * d.hip_half
            far = abs(fl[0] - hip_a) > 0.42 * d.k
            if err > 0.065 * d.k or far:
                if o.planted or speed > 2.2 or far:
                    f.planted, f.hop, f.t0, f.dur = False, False, now, dur
                    f.sx, f.sy, f.ex, f.ey = f.x, f.y, tx, ty
                    f.syaw, f.eyaw = f.yaw, yaw
                    f.lift_max = (0.045 + 0.012 * min(speed, 3.0)) * d.k
                    break           # one foot at a time

    # ---- arm -----------------------------------------------------------------------
    def _grip(self, center: Vec, q, shoulder: Vec):
        """Hand and wrist for a paddle at center / q (shakehand grip)."""
        n, h = paddle_dirs(q)
        hand = _sub(center, _mul(h, GRIP))
        reach_dir = _unit(_sub(hand, shoulder), h)
        wdir = _unit(_add(_mul(h, 0.55), _mul(reach_dir, 0.45)), h)
        wrist = _sub(hand, _mul(wdir, self.d.hand))
        return hand, wrist

    def _paddle_pole(self, torso: _Torso, hand: Vec) -> Vec:
        s = self.s
        rel = (hand[0] - torso.chest[0]) * s
        w_bh = _smooth((0.08 - rel) / 0.25)
        side = (s, 0.0, 0.0)
        fh = _unit(_add(_add((0.0, 0.0, -0.75), _mul(side, 0.55)), (0.0, -0.20, 0.0)))
        bh = _unit(_add(_add(_mul(torso.fwd, 0.40), _mul(side, 0.75)), (0.0, 0.0, -0.40)))
        return _unit(_lerp(fh, bh, w_bh), fh)

    def _two_bone(self, root: Vec, target: Vec, l1: float, l2: float, pole: Vec):
        """Basic two-bone IK: (middle joint, end joint, reached)."""
        dvec = _sub(target, root)
        dist = _len(dvec)
        e = _unit(dvec, (0.0, 0.0, -1.0))
        dd = _clamp(dist, abs(l1 - l2) + 1e-4, l1 + l2 - 1e-4)
        a = (l1 * l1 - l2 * l2 + dd * dd) / (2 * dd)
        r = math.sqrt(max(0.0, l1 * l1 - a * a))
        p0 = _sub(pole, _mul(e, _dot(pole, e)))
        p0 = _unit(p0, _unit(_cross(e, (1.0, 0.0, 0.0)), (0.0, 1.0, 0.0)))
        mid = _add(_add(root, _mul(e, a)), _mul(p0, r))
        end = _add(root, _mul(e, dd))
        return mid, end, abs(dd - dist) < 1e-3

    def _clearance(self, p, q, torso: _Torso) -> float:
        """Distance of segment p-q outside the torso capsule (negative: inside)."""
        return segment_distance(p, q, torso.pelvis, torso.chest) - self.d.torso_r

    def _arm_ik(self, shoulder: Vec, wrist: Vec, pole: Vec, torso: _Torso):
        """Two-bone IK with the elbow chosen on its circle so the arm keeps clear of the body."""
        d = self.d
        l1, l2 = d.upper_arm, d.forearm
        dvec = _sub(wrist, shoulder)
        dist = _len(dvec)
        e = _unit(dvec, (0.0, 1.0, 0.0))
        dd = _clamp(dist, abs(l1 - l2) + 1e-4, l1 + l2 - 1e-4)
        a = (l1 * l1 - l2 * l2 + dd * dd) / (2 * dd)
        r = math.sqrt(max(0.0, l1 * l1 - a * a))
        center = _add(shoulder, _mul(e, a))
        p0 = _sub(pole, _mul(e, _dot(pole, e)))
        p0 = _unit(p0, _unit(_cross(e, (0.0, 0.0, 1.0)), (1.0, 0.0, 0.0)))
        p1 = _cross(e, p0)
        w = _add(shoulder, _mul(e, dd))
        best, best_cost = None, 1e9
        need_fore = CLEAR + 0.006
        for ang in self.ANGLES:
            p = _add(_mul(p0, math.cos(ang)), _mul(p1, math.sin(ang)))
            elbow = _add(center, _mul(p, r))
            c_fore = self._clearance(elbow, w, torso)
            c_up = segment_distance(_lerp(shoulder, elbow, 0.3), elbow, torso.pelvis, torso.chest) - d.torso_r
            c_head = segment_distance(elbow, w, torso.head, torso.head) - d.head_r
            cost = (ang / math.pi) ** 2
            cost += 250.0 * max(0.0, need_fore - c_fore) + 60.0 * max(0.0, 0.0 - c_up)
            cost += 40.0 * max(0.0, 0.02 - c_head)
            if elbow[2] > shoulder[2] + 0.12:          # elbows rarely go far above the shoulder
                cost += 2.0 * (elbow[2] - shoulder[2] - 0.12)
            if cost < best_cost:
                best, best_cost = elbow, cost
        return best, w, abs(dd - dist) < 1e-3

    def _paddle_segments(self, center: Vec, q, shoulder: Vec):
        n, h = paddle_dirs(q)
        t = _cross(h, n)
        hand, wrist = self._grip(center, q, shoulder)
        rim = [_add(center, _add(_mul(h, BLADE_R * math.cos(2 * math.pi * k / 12)),
                                 _mul(t, BLADE_R * math.sin(2 * math.pi * k / 12)))) for k in range(12)]
        segs = [(wrist, hand), (hand, _sub(center, _mul(h, NECK_L)))]
        segs += [(rim[k], rim[(k + 1) % 12]) for k in range(12)]
        return segs

    def _push_out(self, center: Vec, q, torso: _Torso) -> Vec:
        """Move the paddle (with the hand) out of the torso capsule and the head if needed."""
        d = self.d
        sh = torso.r_sh if self.s > 0 else torso.l_sh
        need = d.torso_r + CLEAR + 0.003
        need_h = d.head_r + 0.03
        for _ in range(5):
            worst, wdir = 0.0, None
            for a, b in self._paddle_segments(center, q, sh):
                c1, c2 = segment_closest(a, b, torso.pelvis, torso.chest)
                dv = _sub(c1, c2)
                dist = _len(dv)
                if dist < need and need - dist > worst:
                    worst = need - dist
                    out = _unit((dv[0], dv[1], 0.0), torso.fwd) if dist > 1e-6 else torso.fwd
                    wdir = _unit(_add(out, _mul(torso.fwd, 0.6)), torso.fwd)
                ch = closest_on_segment(torso.head, a, b)
                dh = _sub(ch, torso.head)
                dist_h = _len(dh)
                if dist_h < need_h and need_h - dist_h > worst:
                    worst = need_h - dist_h
                    wdir = _unit(dh, torso.fwd)
            if worst <= 1e-4:
                break
            center = _add(center, _mul(wdir, worst + 0.002))
        return center

    # ---- free arm ----------------------------------------------------------------
    def _free_target(self, inp: AnimInput, now: float, dt: float, torso: _Torso, ball: Vec, info) -> Vec:
        d = self.d
        s = self.s
        fs = -s                                   # free side in local a
        fwd_h = _unit((torso.fwd[0], torso.fwd[1], 0.0), (0.0, 1.0, 0.0))
        right_h = _cross(fwd_h, (0.0, 0.0, 1.0))

        def frame(o):
            return _add(torso.chest, _add(_add(_mul(right_h, o[0]), _mul(fwd_h, o[1])), (0.0, 0.0, o[2])))

        m = self.mode
        age = now - self.mode_t0
        osh = torso.l_sh if s > 0 else torso.r_sh
        absolute = None
        if m == "serve_wait" and inp.serve_ball is not None:
            sb = self._to_local(inp.serve_ball)
            held = _sub(sb, (0.0, 0.0, 0.035))
            if self.toss_t is None:
                rising = self.prev_serve is not None and sb[2] > self.prev_serve[2] + 0.002
                if rising and sb[2] > torso.chest[2] - 0.15:
                    self.toss_t = now            # the ball has left the hand
            self.prev_serve = sb
            if self.toss_t is None and _len(_sub(held, osh)) < d.reach + d.hand:
                absolute = held
                self.serve_hand = held
            elif self.serve_hand is not None and self.toss_t is not None and now - self.toss_t < 0.18:
                absolute = self.serve_hand        # the hand finishes the toss, then drops
        else:
            self.toss_t, self.prev_serve, self.serve_hand = None, None, None
        if m == "point_won":
            pump = abs(math.sin(age * 7.0)) if age < 1.2 else 0.3
            off = (fs * 0.26, 0.26, 0.08 - 0.12 * pump)
        elif m in ("point_lost", "idle"):
            off = (fs * 0.28, 0.08, -0.42)
        elif m == "serve_wait":
            off = (fs * 0.26, 0.24, -0.20)
        else:
            # The free arm balances: it pulls back a little as a forehand comes through, and
            # moves out to the side when the body leans far forward.
            swing = info.get("phase") == "follow" and info.get("kind") in ("fh_drive", "fh_loop", "smash")
            back = 0.10 if swing else 0.0
            lean_x = _clamp((self.lean.x - 0.38) / 0.25, 0.0, 1.0)
            off = (fs * (0.25 + 0.10 * lean_x), 0.32 - back, -0.28 + 0.06 * lean_x)
        if absolute is not None:
            # Holding the ball: follow it in the body frame with a quick spring (no snap when the
            # hold begins, and the spring carries on smoothly afterwards).
            rel = _sub(absolute, torso.chest)
            o = (_dot(rel, right_h), _dot(rel, fwd_h), rel[2])
            if not self.free_init:
                self.free_target.reset(o)
                self.free_init = True
            for sp in self.free_target.s:
                sp.omega = 22.0
            return self._keep_clear(frame(self.free_target.update(o, dt)), torso)
        for sp in self.free_target.s:
            sp.omega = 12.0
        if not self.free_init:
            self.free_target.reset(off)
            self.free_init = True
        return self._keep_clear(frame(self.free_target.update(off, dt)), torso)

    def _keep_clear(self, p: Vec, torso: _Torso) -> Vec:
        """Push a free-hand target out of the torso capsule and the head (horizontally)."""
        d = self.d
        for _ in range(3):
            qa = closest_on_segment(p, torso.pelvis, torso.chest)
            dv = _sub(p, qa)
            dist = _len(dv)
            need = d.torso_r + CLEAR + 0.03
            if dist < need:
                out = _unit((dv[0], dv[1], 0.0), torso.fwd)
                p = _add(p, _mul(out, need - dist + 0.002))
                continue
            dh = _sub(p, torso.head)
            if _len(dh) < d.head_r + 0.05:
                p = _add(p, _mul(_unit(dh, torso.fwd), d.head_r + 0.052 - _len(dh)))
                continue
            break
        return p

    def _free_arm(self, shoulder: Vec, target: Vec, torso: _Torso):
        d = self.d
        # The hand ends at the target; the wrist a hand's length back towards the shoulder.
        wrist_t = _sub(target, _mul(_unit(_sub(target, shoulder), (0.0, 1.0, 0.0)), d.hand))
        fs = -self.s
        pole = _unit((fs * 0.55, -0.15, -0.80))
        elbow, wrist, _ = self._arm_ik(shoulder, wrist_t, pole, torso)
        hand = _add(wrist, _mul(_unit(_sub(target, wrist), _unit(_sub(wrist, elbow))), d.hand))
        return elbow, wrist, hand


def bone_lengths(skel: Skeleton, bones) -> dict:
    """Length of every bone of a skeleton (for tests)."""
    j = skel.joints
    return {(a, b): math.dist(j[a], j[b]) for a, b in bones}
