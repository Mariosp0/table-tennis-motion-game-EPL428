"""Swing analysis from the board's raw 200 Hz stream.

What one sensor on the paddle can and cannot tell (checked with the motion
test in data/checks/motion_test): it reliably tells *which* stroke, *when* and
*how hard*, because each stroke rotates the paddle about its own axis; it
cannot tell where the hand is (reaching left or right barely changes the
paddle's heading, and the ready pose itself varies as much as left vs right).
So the game uses the board for the stroke and moves the player's feet itself.

For each swing this module reports, about 120 ms after the onset:
- power: peak linear acceleration (gravity removed, 70%) and rotation (30%);
  a wrist flick under 1.6 g is "too soft",
- the stroke, recognised from the player's own example swings
  (game/stroke_id.py) until the board's CNN is trained,
- the paddle's turn during the swing, used for direction (more across the
  body than usual = cross-court).
It also counts swing onsets as soon as they happen, so the game can start the
swing animation at once.

Live paddle (like motion-control games): after a one-off calibration, which finds
the paddle's handle and face directions in the sensor's frame (they are fixed by
how the board is taped on), the orientation filter turns the board's attitude
into the on-screen paddle's tilt and facing, 200 times a second. Tilt comes
straight from gravity; the heading is re-zeroed (face towards the net) whenever
the paddle is held still, so gyro drift never builds up. Where the hand is in
space is not tracked (one sensor cannot), so the game still moves you to the ball.

The whole swing (state()): with the calibration, every sample's linear
acceleration is turned into the world frame (gravity removed) and integrated
into the paddle's velocity, and that into a displacement from its rest position.
Short windows like a swing integrate well (gyro orientation is accurate over a
second); drift is held off by a zero-velocity update whenever the paddle is
still, a gentle leak otherwise, and a displacement that springs back to rest.
A one-second history lets the game ask for the state at any recent moment, or
predict up to 80 ms past the newest sample to cover the link delay.
"""
from __future__ import annotations

import json
import math
from collections import deque
from dataclasses import dataclass

from common import windowing as W
from .paddle_state import PaddleState
from .stroke_id import ROOT, TEMPLATES, StrokeId, features

CALIB = ROOT / "data" / "paddle_calib.json"
STILL_DPS = 25.0               # below this rotation the paddle counts as still
STILL_RAD2 = math.radians(STILL_DPS) ** 2
REZERO_S = 0.4                 # still this long: re-zero the heading if it is off by a little ...
REZERO_MAX_DEG = 35.0          # ... (at most this much: a turned rest after a stroke is not "ready") ...
REZERO_LONG_S = 2.0            # ... or by any amount after a long rest (between points)
PUSH_G = 0.8                   # calibration push: starts at the first sample above this linear acceleration
PUSH_AVG_N = 6                 # ... and its direction is the mean of the first 30 ms
PUSH_MAX_TILT = 0.6            # |vertical| / |push| above this (about 37 degrees): rejected as not horizontal

# Paddle velocity / displacement (state())
G_MS2 = 9.81
ZUPT_RAD = math.radians(25.0)  # zero-velocity update: rotation below this ...
ZUPT_G = 0.08                  # ... and | |acc| - 1 g | below this (QMI8658 offsets reach ~40 mg) ...
ZUPT_N = 8                     # ... for 40 ms
ZUPT_K = 0.7                   # per-sample velocity decay while still (time constant ~14 ms)
TAU_V_SWING = 2.0              # velocity leak (s) during vigorous motion: keeps swing speeds honest
TAU_V_SLOW = 0.8               # ... otherwise: bounds drift during slow, never-still movement
FAST_RAD = 2.0                 # vigorous: rotation above this (rad/s) ...
FAST_ACC = 4.0                 # ... or linear acceleration above this (m/s^2)
TAU_D = 0.6                    # displacement springs back to rest with this time constant (s) ...
TAU_D_STILL = 0.25             # ... faster when still
D_MAX = 0.8                    # m
HIST_N = 220                   # per-sample history, ~1.1 s
MAX_GAP = 20                   # lost samples up to this many (100 ms) are bridged at the last rates
PREDICT_MAX = 0.08             # s, furthest prediction past the newest sample
# Gravity correction of the tilt: in a swing the accelerometer is not measuring gravity even
# when it happens to read 1 g, and a wrong correction tilts the paddle for the rest of the swing.
# So: full gain only when nearly still, a weak gain while moving if the reading already agrees
# with gravity within a few degrees, and none otherwise (the gyro alone is accurate over a swing).
STATIC_RAD = 0.35              # nearly still: rotation below this (rad/s) ...
STATIC_G = 0.06                # ... and | |acc| - 1 g | below this
MOVING_G = 0.10                # moving: | |acc| - 1 g | below this ...
MOVING_SIN = 0.15              # ... and within ~9 degrees of the gravity estimate ...
MOVING_KP = 0.5                # ... corrects with this gain
CORRECT_MAX_RAD = 3.5          # and never above this rotation (rad/s)
FAST_V2 = 1.0                  # (m/s)^2: moving faster than 1 m/s also counts as vigorous for the leaks
TAU_D_FAST = 1.5               # displacement spring while moving fast: keeps the swing's path shape

DT = 1.0 / W.RATE_HZ
KP = 2.0                       # gravity correction gain of the orientation filter
SOFT_LIN_G = 1.6               # swings below this linear acceleration are "too soft"
FULL_LIN_G = 5.5               # ... and at this they are full power
SOFT_DPS, FULL_DPS = 400.0, 1000.0


def _qmul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw)


def _qnorm(q):
    n = math.sqrt(sum(c * c for c in q)) or 1.0
    return tuple(c / n for c in q)


def _gravity_body(q):
    """World 'up' expressed in the sensor frame."""
    w, x, y, z = q
    return (2 * (x * z - w * y), 2 * (w * x + y * z), w * w - x * x - y * y + z * z)


def _rotate(q, v):
    """Vector v from the sensor frame into the world frame (q is sensor -> world)."""
    w, x, y, z = q
    vx, vy, vz = v
    # t = 2 * cross(q.xyz, v); v' = v + w * t + cross(q.xyz, t)
    tx, ty, tz = 2 * (y * vz - z * vy), 2 * (z * vx - x * vz), 2 * (x * vy - y * vx)
    return (vx + w * tx + (y * tz - z * ty), vy + w * ty + (z * tx - x * tz), vz + w * tz + (x * ty - y * tx))


def _unit(v):
    n = math.sqrt(sum(c * c for c in v)) or 1.0
    return tuple(c / n for c in v)


def _turn(v, a):
    """Rotate a world vector about the vertical axis so a heading of `a` radians becomes 0."""
    x, y, z = v
    c, s = math.cos(a), math.sin(a)
    return (x * c - y * s, x * s + y * c, z)


def _qexp(rx, ry, rz):
    """Unit quaternion for the rotation vector (rx, ry, rz) (radians, exact for any angle)."""
    ang = math.sqrt(rx * rx + ry * ry + rz * rz)
    if ang < 1e-9:
        return (1.0, 0.5 * rx, 0.5 * ry, 0.5 * rz)
    s = math.sin(0.5 * ang) / ang
    return (math.cos(0.5 * ang), rx * s, ry * s, rz * s)


def _extrapolate_v(v, a, h):
    """Velocity h seconds on, following the path's curvature: the acceleration along the
    velocity changes the speed, the part across it turns the velocity (exact for a swing
    arc at constant speed, where straight-line extrapolation overshoots the speed).
    The acceleration is held constant: extrapolating its trend was tried and gave large
    outliers wherever it changes sharply (swing ends, impacts)."""
    vx, vy, vz = v
    s = math.sqrt(vx * vx + vy * vy + vz * vz)
    if s < 0.3:
        return (vx + a[0] * h, vy + a[1] * h, vz + a[2] * h)
    ux, uy, uz = vx / s, vy / s, vz / s
    ap = a[0] * ux + a[1] * uy + a[2] * uz
    px, py, pz = a[0] - ap * ux, a[1] - ap * uy, a[2] - ap * uz
    an = math.sqrt(px * px + py * py + pz * pz)
    s1 = max(0.0, s + ap * h)
    if an < 1e-6:
        return (ux * s1, uy * s1, uz * s1)
    ang = an / s * h
    c, sn = math.cos(ang), math.sin(ang)
    px, py, pz = px / an, py / an, pz / an
    return ((ux * c + px * sn) * s1, (uy * c + py * sn) * s1, (uz * c + pz * sn) * s1)


def _wrap(deg: float) -> float:
    return (deg + 180.0) % 360.0 - 180.0


def _heading(q) -> float:
    """Twist of the paddle about the vertical axis, in degrees (-180..180)."""
    w, _, _, z = q
    return _wrap(math.degrees(2 * math.atan2(z, w)))


@dataclass
class SwingFeatures:
    peak_lin_g: float
    peak_dps: float
    power: float               # 0..1
    soft: bool
    turn_deg: float            # heading change from swing start to contact
    pc_onset: float            # onset on the PC clock
    cls: int | None = None     # recognised stroke 1..5 (None without examples)
    confidence: float = 0.0
    probs: tuple | None = None # probabilities of strokes 1..5 from the stroke CNN (game/stroke_cnn.py)


class MotionTracker:
    EMIT_AFTER = 24            # report the swing 120 ms after onset, at contact (LEAD_S in match.py)
    MIN_EARLY = 10             # an early reading needs 50 ms of swing: enough to judge its power

    def __init__(self) -> None:
        self.q = (1.0, 0.0, 0.0, 0.0)
        self.strokes = StrokeId()
        # The stroke CNN trained on the recorded sessions (training/train_early.py); the
        # few example swings in data/stroke_templates.json are only a fallback.
        from .stroke_cnn import StrokeCNN
        self.cnn = StrokeCNN()
        self.bias = (0.0, 0.0, 0.0)
        if TEMPLATES.exists():
            self.bias = tuple(json.loads(TEMPLATES.read_text()).get("bias", self.bias))
        # ring of (board index, t_ms, raw6, linear acceleration g, heading deg)
        self.ring: deque = deque(maxlen=W.WINDOW_RAW + 20)
        self._above = self._remaining = self._refractory = self._emit_in = 0
        self._capturing = False
        self._onset_index = 0
        self.new_onsets = 0
        self.last: SwingFeatures | None = None
        # Live paddle
        self.face_s = self.handle_s = None      # paddle face normal / handle axis in the sensor frame
        self.load_calibration()
        self.yaw0 = 0.0
        self.still_n = 0
        self.acc_still = (0.0, 0.0, 1.0)        # mean acceleration while still (gravity, sensor frame)
        self._push_armed = False
        self.push_vec = None
        self.push_tilt = 0.0                    # |vertical| / |push| of the last calibration push
        self._push_n = 0
        self._push_sum = (0.0, 0.0, 0.0)        # sensor frame
        self._push_wsum = (0.0, 0.0, 0.0)       # world frame (for the horizontality check)
        # Paddle motion, integrated in the filter's world frame (z up, heading arbitrary);
        # state() turns it by yaw0 into the game frame, so a re-zero turns the whole history.
        self._w = (0.0, 0.0, 0.0)               # latest bias-corrected rotation rate, sensor frame, rad/s
        self.vel_f = (0.0, 0.0, 0.0)            # m/s
        self.disp_f = (0.0, 0.0, 0.0)           # m from the rest position
        self._a_prev = (0.0, 0.0, 0.0)          # m/s^2, last linear acceleration
        self._zupt_n = 0
        self._last_idx: int | None = None       # board sample index, to bridge lost samples
        # (board t_ms, q, vel_f, disp_f, acc_f, w_s, still) per sample
        self.hist: deque = deque(maxlen=HIST_N)

    # ---- Live paddle ------------------------------------------------------------
    def load_calibration(self) -> None:
        try:
            d = json.loads(CALIB.read_text())
            self.face_s, self.handle_s = tuple(d["face"]), tuple(d["handle"])
        except (OSError, ValueError, KeyError):
            self.face_s = self.handle_s = None

    def calibrated(self) -> bool:
        return self.face_s is not None

    def still_seconds(self) -> float:
        """How long the paddle has been at rest: not turning AND not accelerating (a slide
        without turning is not "still", so gravity is never sampled during one)."""
        return self._zupt_n * DT

    def arm_push(self) -> None:
        self._push_armed, self.push_vec, self.push_tilt = True, None, 0.0
        self._push_n = 0
        self._push_sum = self._push_wsum = (0.0, 0.0, 0.0)

    def push_too_steep(self) -> bool:
        """The last calibration push went up or down rather than towards the screen."""
        return self.push_tilt > PUSH_MAX_TILT

    def set_calibration(self, handle_s, push_s) -> bool:
        """handle_s: gravity in the ready pose; push_s: acceleration at the start of a push to the net."""
        h = _unit(handle_s)
        d = sum(a * b for a, b in zip(push_s, h))
        n = tuple(a - d * b for a, b in zip(push_s, h))
        if math.sqrt(sum(c * c for c in n)) < 0.3:
            return False                       # the push was mostly along the handle: try again
        self.face_s, self.handle_s = _unit(n), h
        try:
            CALIB.parent.mkdir(parents=True, exist_ok=True)
            CALIB.write_text(json.dumps({"face": list(self.face_s), "handle": list(self.handle_s)}, indent=1))
        except OSError:
            pass
        self._rezero()
        return True

    def rezero(self) -> None:
        """Take the current paddle heading as "face towards the net" (for moments the
        game knows the player is in the ready pose, e.g. waiting to serve)."""
        self._rezero()

    def _rezero(self, max_deg: float | None = None) -> None:
        """max_deg: only correct a heading error up to this size (drift), so resting with the
        paddle turned after a stroke does not count as the ready pose."""
        if self.face_s is None:
            return
        n = _rotate(self.q, self.face_s)
        if abs(n[2]) < 0.6:                    # only with the face roughly upright
            heading = math.atan2(n[0], n[1])
            if max_deg is not None and abs(_wrap(math.degrees(heading - self.yaw0))) > max_deg:
                return
            self.yaw0 = heading

    def paddle_dirs(self):
        """(face normal, handle axis) in the world frame (x right, y to the net, z up), or None."""
        if self.face_s is None:
            return None
        return (_turn(_rotate(self.q, self.face_s), self.yaw0), _turn(_rotate(self.q, self.handle_s), self.yaw0))

    # ---- The whole swing ---------------------------------------------------------
    def state(self, board_to_pc, at: float | None = None) -> PaddleState | None:
        """The real paddle at PC time `at` (None: the newest sample), or None until calibrated.

        Inside the ~1.1 s history the state is interpolated between samples; past the
        newest sample it is predicted (orientation from the rotation rate and its trend,
        velocity along the path's curvature, displacement from the velocity), at most
        PREDICT_MAX ahead: then `t` reports the moment actually described (< at) and `age`
        the prediction used. Before the oldest sample, the oldest state is returned.
        board_to_pc must be the link's linear board-ms -> PC-seconds map."""
        if self.face_s is None or not self.hist:
            return None
        hist = self.hist
        new = hist[-1]
        t_new = board_to_pc(new[0])
        if at is None or at >= t_new:
            h = 0.0 if at is None else min(at - t_new, PREDICT_MAX)
            if h <= 1e-6:
                return self._pack(new, t_new, 0.0)
            return self._predict(new, hist[-2] if len(hist) > 1 else new, t_new, h)
        target = (at - board_to_pc(0.0)) * 1000.0        # `at` on the board's clock (ms)
        later = new
        for i in range(len(hist) - 2, -1, -1):
            e = hist[i]
            if e[0] <= target:
                span = later[0] - e[0]
                f = (target - e[0]) / span if span > 0 else 0.0
                return self._pack(self._lerp(e, later, f), at, 0.0)
            later = e
        return self._pack(hist[0], board_to_pc(hist[0][0]), 0.0)

    def _pack(self, e, t: float, age: float) -> PaddleState:
        _, q, v, d, _, w, still = e
        y = self.yaw0
        vel = _turn(v, y)
        return PaddleState(t=t, normal=_turn(_rotate(q, self.face_s), y), handle=_turn(_rotate(q, self.handle_s), y),
                           vel=vel, omega=_turn(_rotate(q, w), y), disp=_turn(d, y),
                           speed=math.sqrt(vel[0] ** 2 + vel[1] ** 2 + vel[2] ** 2), still=still, age=age)

    @staticmethod
    def _lerp(a, b, f):
        qa, qb = a[1], b[1]
        if qa[0] * qb[0] + qa[1] * qb[1] + qa[2] * qb[2] + qa[3] * qb[3] < 0:
            qb = (-qb[0], -qb[1], -qb[2], -qb[3])
        g = 1.0 - f

        def mix(u, w):
            return (u[0] * g + w[0] * f, u[1] * g + w[1] * f, u[2] * g + w[2] * f)

        q = _qnorm((qa[0] * g + qb[0] * f, qa[1] * g + qb[1] * f, qa[2] * g + qb[2] * f, qa[3] * g + qb[3] * f))
        return (a[0] * g + b[0] * f, q, mix(a[2], b[2]), mix(a[3], b[3]), mix(a[4], b[4]), mix(a[5], b[5]),
                b[6] if f >= 0.5 else a[6])

    def _predict(self, new, prev, t_new: float, h: float) -> PaddleState:
        t_ms, q0, v0, d0, a0, w0, still = new
        wp = prev[5]
        # Rotation rate at the end of the horizon from its trend over the last sample, limited
        # so a slowing swing stops rather than reverses; the turn uses the mean rate.
        k = h / max(DT, (t_ms - prev[0]) / 1000.0)
        w1 = (w0[0] + (w0[0] - wp[0]) * k, w0[1] + (w0[1] - wp[1]) * k, w0[2] + (w0[2] - wp[2]) * k)
        if w1[0] * w0[0] + w1[1] * w0[1] + w1[2] * w0[2] < 0:
            w1 = (0.0, 0.0, 0.0)
        q1 = _qnorm(_qmul(q0, _qexp(0.5 * (w0[0] + w1[0]) * h, 0.5 * (w0[1] + w1[1]) * h,
                                    0.5 * (w0[2] + w1[2]) * h)))
        v1 = _extrapolate_v(v0, a0, h)
        d1 = (d0[0] + 0.5 * (v0[0] + v1[0]) * h, d0[1] + 0.5 * (v0[1] + v1[1]) * h,
              d0[2] + 0.5 * (v0[2] + v1[2]) * h)
        n = math.sqrt(d1[0] ** 2 + d1[1] ** 2 + d1[2] ** 2)
        if n > D_MAX:
            d1 = (d1[0] * D_MAX / n, d1[1] * D_MAX / n, d1[2] * D_MAX / n)
        return self._pack((t_ms + h * 1000.0, q1, v1, d1, a0, w1, still), t_new + h, h)

    def feed(self, samples, board_to_pc) -> list[SwingFeatures]:
        """samples: (index, t_ms, ax, ay, az, gx, gy, gz) in g and dps."""
        out = []
        rezero_n, rezero_long_n = int(REZERO_S / DT), int(REZERO_LONG_S / DT)
        for idx, t_ms, ax, ay, az, gx, gy, gz in samples:
            # Lost samples (a dropped packet) would otherwise lose their share of the turn
            # and the speed: bridge the gap at the current rates.
            gap = 1 if self._last_idx is None else idx - self._last_idx
            self._last_idx = idx
            dt = DT * gap if 1 < gap <= MAX_GAP else DT
            self._update(ax, ay, az, gx, gy, gz, dt)
            q = self.q
            g = _gravity_body(q)
            lx, ly, lz = ax - g[0], ay - g[1], az - g[2]
            lv = (lx, ly, lz)
            lin = math.sqrt(lx * lx + ly * ly + lz * lz)
            wx, wy, wz = self._w
            w2 = wx * wx + wy * wy + wz * wz
            acc_g = math.sqrt(ax * ax + ay * ay + az * az)
            if w2 < STILL_RAD2:
                self.still_n += 1
                if abs(acc_g - 1.0) < ZUPT_G:            # gravity sample only when truly at rest
                    k = 0.05
                    s = self.acc_still
                    self.acc_still = (s[0] + k * (ax - s[0]), s[1] + k * (ay - s[1]), s[2] + k * (az - s[2]))
                if self.still_n == rezero_n:
                    self._rezero(REZERO_MAX_DEG)
                elif self.still_n == rezero_long_n:
                    self._rezero()
            else:
                self.still_n = 0
            af = _rotate(q, lv)                          # linear acceleration, filter world frame (g)
            if self._push_armed and (self._push_n or lin > PUSH_G):
                s, ws = self._push_sum, self._push_wsum
                self._push_sum = (s[0] + lx, s[1] + ly, s[2] + lz)
                self._push_wsum = (ws[0] + af[0], ws[1] + af[1], ws[2] + af[2])
                self._push_n += 1
                if self._push_n >= PUSH_AVG_N:
                    s, ws = self._push_sum, self._push_wsum
                    n = self._push_n
                    wn = math.sqrt(ws[0] ** 2 + ws[1] ** 2 + ws[2] ** 2) or 1.0
                    self.push_tilt = abs(ws[2]) / wn
                    self.push_vec, self._push_armed = (s[0] / n, s[1] / n, s[2] / n), False
            self._integrate(t_ms, q, af, w2, acc_g, dt)
            self.ring.append((idx, t_ms, (ax, ay, az, gx, gy, gz), lin, _heading(q)))
            f = self._detect(gx, gy, gz, board_to_pc)
            if f:
                out.append(f)
        return out

    def _update(self, ax, ay, az, gx, gy, gz, dt: float = DT) -> None:
        b = self.bias
        wx, wy, wz = math.radians(gx - b[0]), math.radians(gy - b[1]), math.radians(gz - b[2])
        pw = self._w
        self._w = (wx, wy, wz)
        # The turn between two samples uses the mean of their rates (trapezoid): during a
        # 1000 deg/s swing the end-point rate alone puts the paddle a degree or two ahead.
        mx, my, mz = 0.5 * (wx + pw[0]), 0.5 * (wy + pw[1]), 0.5 * (wz + pw[2])
        an = math.sqrt(ax * ax + ay * ay + az * az)
        w2 = wx * wx + wy * wy + wz * wz
        dev = abs(an - 1.0)
        if dev < MOVING_G and w2 < CORRECT_MAX_RAD * CORRECT_MAX_RAD:
            vx, vy, vz = _gravity_body(self.q)
            cx, cy, cz = (ay * vz - az * vy) / an, (az * vx - ax * vz) / an, (ax * vy - ay * vx) / an
            if dev < STATIC_G and w2 < STATIC_RAD * STATIC_RAD:
                k = KP
            elif cx * cx + cy * cy + cz * cz < MOVING_SIN * MOVING_SIN:
                k = MOVING_KP
            else:
                k = 0.0
            mx += k * cx
            my += k * cy
            mz += k * cz
        if dt == DT:
            self.q = _qnorm(_qmul(self.q, (1.0, 0.5 * mx * DT, 0.5 * my * DT, 0.5 * mz * DT)))
        else:
            self.q = _qnorm(_qmul(self.q, _qexp(mx * dt, my * dt, mz * dt)))

    def _integrate(self, t_ms, q, af, w2: float, acc_g: float, dt: float = DT) -> None:
        """One step of velocity and displacement (filter world frame), and the history.
        dt: one sample, or a bridged gap of lost samples."""
        afx, afy, afz = af[0] * G_MS2, af[1] * G_MS2, af[2] * G_MS2
        if w2 < ZUPT_RAD * ZUPT_RAD and abs(acc_g - 1.0) < ZUPT_G:
            self._zupt_n += 1
        else:
            self._zupt_n = 0
        still = self._zupt_n >= ZUPT_N
        vx, vy, vz = self.vel_f
        pa = self._a_prev
        h = 0.5 * dt
        nvx = vx + (pa[0] + afx) * h
        nvy = vy + (pa[1] + afy) * h
        nvz = vz + (pa[2] + afz) * h
        fast_v = nvx * nvx + nvy * nvy + nvz * nvz > FAST_V2
        if still:
            k = ZUPT_K if dt == DT else ZUPT_K ** (dt / DT)
        elif fast_v or w2 > FAST_RAD * FAST_RAD or afx * afx + afy * afy + afz * afz > FAST_ACC * FAST_ACC:
            k = 1.0 - dt / TAU_V_SWING
        else:
            k = 1.0 - dt / TAU_V_SLOW
        nvx, nvy, nvz = nvx * k, nvy * k, nvz * k
        kd = 1.0 - dt / (TAU_D_STILL if still else TAU_D_FAST if fast_v else TAU_D)
        dx, dy, dz = self.disp_f
        dx = (dx + (vx + nvx) * h) * kd
        dy = (dy + (vy + nvy) * h) * kd
        dz = (dz + (vz + nvz) * h) * kd
        n2 = dx * dx + dy * dy + dz * dz
        if n2 > D_MAX * D_MAX:
            s = D_MAX / math.sqrt(n2)
            dx, dy, dz = dx * s, dy * s, dz * s
        self.vel_f = (nvx, nvy, nvz)
        self.disp_f = (dx, dy, dz)
        self._a_prev = (afx, afy, afz)
        self.hist.append((t_ms, q, self.vel_f, self.disp_f, self._a_prev, self._w, still))

    def _start(self, gx: float, gy: float, gz: float, mag: float) -> None:
        self._capturing = True
        self._remaining = W.POST_SAMPLES - W.ONSET_COUNT
        self._emit_in = self.EMIT_AFTER - (W.ONSET_COUNT - 1)
        self._onset_index = self.ring[-1][0] - (W.ONSET_COUNT - 1)
        self._above = self._rev = self._refractory = 0
        self._dir = (gx / mag, gy / mag, gz / mag)
        self.new_onsets += 1

    def _detect(self, gx, gy, gz, board_to_pc) -> SwingFeatures | None:
        """Same onset rules as the board (common/windowing.py), plus one: rotation the other
        way (the forward swing after a backswing) starts a new swing at once, even during
        the capture or the dead time after it. Without this the backswing was timed and
        the real swing, inside the dead time, was never seen ("too early")."""
        mag = math.sqrt(gx * gx + gy * gy + gz * gz)
        out = None
        d = getattr(self, "_dir", None)
        if d is not None and (self._capturing or self._refractory > 0):
            proj = gx * d[0] + gy * d[1] + gz * d[2]
            self._rev = self._rev + 1 if proj < -W.ONSET_DPS else 0
            if self._rev >= W.ONSET_COUNT:
                # A backswing already reported stays in the list (the match picks the swing
                # nearest the ideal moment); one too short to have been reported is dropped.
                self._start(gx, gy, gz, mag)
                return None
        if self._capturing:
            self._remaining -= 1
            self._emit_in -= 1
            if self._emit_in == 0:
                out = self._features(board_to_pc)
            if self._remaining == 0:
                self._capturing = False
                self._refractory = W.REFRACTORY_SAMPLES
            return out
        if self._refractory > 0:
            self._refractory -= 1
            self._above = 0
            return None
        self._above = self._above + 1 if mag > W.ONSET_DPS else 0
        if self._above == W.ONSET_COUNT and len(self.ring) >= W.PRE_SAMPLES + W.ONSET_COUNT:
            self._start(gx, gy, gz, mag)
        return None

    def early(self, board_to_pc) -> SwingFeatures | None:
        """The swing in progress, read from the samples that have arrived so far,
        before its full report. Lets the game hit the ball the moment it reaches
        the racket instead of holding it until EMIT_AFTER samples are in."""
        if not self._capturing or self._emit_in <= 0:
            return None
        if self.EMIT_AFTER - self._emit_in + 1 < self.MIN_EARLY:
            return None
        return self._features(board_to_pc)

    def _features(self, board_to_pc) -> SwingFeatures:
        ring = list(self.ring)
        onset_pos = next((i for i, r in enumerate(ring) if r[0] == self._onset_index),
                         len(ring) - self.EMIT_AFTER)
        win = ring[max(0, onset_pos - W.PRE_SAMPLES):]
        onset_pos = min(onset_pos, W.PRE_SAMPLES)
        lin = max(r[3] for r in win)
        dps = max(math.sqrt(r[2][3] ** 2 + r[2][4] ** 2 + r[2][5] ** 2) for r in win)
        a = max(0.0, min(1.0, (lin - SOFT_LIN_G) / (FULL_LIN_G - SOFT_LIN_G)))
        b = max(0.0, min(1.0, (dps - SOFT_DPS) / (FULL_DPS - SOFT_DPS)))
        contact = min(len(win) - 1, onset_pos + 24)          # about 120 ms after onset
        turn = _wrap(win[contact][4] - win[max(0, onset_pos - 10)][4])
        raw = [r[2] for r in win]
        probs = None
        if self.cnn.ok:
            # The stroke CNN on what has been seen of the swing so far (trained on cut windows).
            from .stroke_cnn import window_from_raw
            pr = self.cnn.probs(window_from_raw(raw, onset_pos))
            probs = tuple(float(v) for v in pr)
            cls, conf = int(pr.argmax()) + 1, float(pr.max())
        else:
            # Fallback: the player's example swings; features() wants 250 ms, so pad.
            raw += [raw[-1]] * max(0, onset_pos + 50 - len(raw))
            guess = self.strokes.classify(features(raw, self.bias, onset_pos))
            cls, conf = guess if guess else (None, 0.0)
        f = SwingFeatures(lin, dps, 0.7 * a + 0.3 * b, lin < SOFT_LIN_G, turn,
                          board_to_pc(win[onset_pos][1]), cls, conf, probs)
        self.last = f
        return f
