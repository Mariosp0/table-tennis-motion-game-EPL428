"""Paddle motion from the board's raw 200 Hz stream: where it points, how hard
and in which direction each swing goes.

What a motion sensor can and cannot do: it cannot track where the hand is in
space (double-integrating acceleration drifts within a second), but it can
track the paddle's orientation well over a rally. So:

- Pointing: the paddle's heading (turn about the vertical) relative to the
  ready pose moves your player. Point towards the ball to go and receive it.
- Power: peak linear acceleration (gravity removed) and peak rotation of the
  swing. A wrist flick is too soft to get the ball over the net.
- Direction: how much the paddle turns during the swing compared with your
  usual swing for that side; more across the body = cross-court.

Orientation uses a Mahony complementary filter: gyro integration corrected
towards gravity whenever the paddle is not accelerating much. The ready pose
(heading zero) is taken whenever the paddle is held still, e.g. before a serve.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

from common import windowing as W

DT = 1.0 / W.RATE_HZ
KP = 2.0                       # gravity correction gain
STILL_DPS = 15.0               # below this (hand tremor included) the paddle counts as still
STILL_S = 0.6                  # still for this long -> new gyro bias and ready pose
POINT_RANGE_DEG = 35.0         # this much turn reaches the side of the court
POINT_DEADZONE_DEG = 4.0
SOFT_LIN_G = 1.6               # swings below this linear acceleration are "too soft"
FULL_LIN_G = 5.5               # ... and at this they are full power
SOFT_DPS, FULL_DPS = 400.0, 1000.0
AIM_RANGE_DEG = 25.0           # turn beyond your usual swing that sends the ball to the side line


def _qmul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw)


def _qconj(q):
    return (q[0], -q[1], -q[2], -q[3])


def _qnorm(q):
    n = math.sqrt(sum(c * c for c in q)) or 1.0
    return tuple(c / n for c in q)


def _gravity_body(q):
    """World 'up' expressed in the sensor frame."""
    w, x, y, z = q
    return (2 * (x * z - w * y), 2 * (w * x + y * z), w * w - x * x - y * y + z * z)


def _wrap(deg: float) -> float:
    return (deg + 180.0) % 360.0 - 180.0


def _heading(q_rel) -> float:
    """Twist of a world-frame rotation about the vertical axis, in degrees (-180..180)."""
    w, _, _, z = q_rel
    return _wrap(math.degrees(2 * math.atan2(z, w)))


@dataclass
class SwingFeatures:
    peak_lin_g: float
    peak_dps: float
    power: float               # 0..1
    soft: bool
    turn_deg: float            # heading change from swing start to contact
    pc_onset: float            # onset on the PC clock


class MotionTracker:
    def __init__(self, invert_point: bool = False) -> None:
        self.q = (1.0, 0.0, 0.0, 0.0)
        self.bias = [0.0, 0.0, 0.0]
        self.q_ref = (1.0, 0.0, 0.0, 0.0)  # ready pose, set during calibration only
        self.invert = -1.0 if invert_point else 1.0
        self.still_run = deque()           # gyro samples while still
        self.still = False                 # held still for STILL_S
        # Calibration: ready pose, then point left, then point right.
        self.calib_step = "center"         # center | left | right | done
        self.left_deg = -POINT_RANGE_DEG
        self.right_deg = POINT_RANGE_DEG
        self.ready = False
        # ring of (board index, t_ms, raw6, linear acceleration g, heading deg)
        self.ring: deque = deque(maxlen=W.WINDOW_RAW + 20)
        self.heading_s = 0.0               # lightly smoothed heading for pointing
        # stream onset detector, same rules as the board
        self._above = self._remaining = self._refractory = 0
        self._capturing = False
        self._emit_in = 0
        self._onset_index = 0
        self.last: SwingFeatures | None = None

    # ---- Orientation ------------------------------------------------------------
    def feed(self, samples, board_to_pc) -> list[SwingFeatures]:
        """samples: (index, t_ms, ax, ay, az, gx, gy, gz) in g and dps."""
        out = []
        for idx, t_ms, ax, ay, az, gx, gy, gz in samples:
            self._update(ax, ay, az, gx, gy, gz)
            g = _gravity_body(self.q)
            lin = math.sqrt((ax - g[0]) ** 2 + (ay - g[1]) ** 2 + (az - g[2]) ** 2)
            head = self.heading()
            self.ring.append((idx, t_ms, (ax, ay, az, gx, gy, gz), lin, head))
            f = self._detect(gx, gy, gz, board_to_pc)
            if f:
                out.append(f)
        self._calibrate()
        return out

    def _update(self, ax, ay, az, gx, gy, gz) -> None:
        wx, wy, wz = (math.radians(gx - self.bias[0]), math.radians(gy - self.bias[1]),
                      math.radians(gz - self.bias[2]))
        an = math.sqrt(ax * ax + ay * ay + az * az)
        if 0.85 < an < 1.15:
            vx, vy, vz = _gravity_body(self.q)
            ex = (ay * vz - az * vy) / an
            ey = (az * vx - ax * vz) / an
            ez = (ax * vy - ay * vx) / an
            wx, wy, wz = wx + KP * ex, wy + KP * ey, wz + KP * ez
        self.q = _qnorm(_qmul(self.q, (1.0, 0.5 * wx * DT, 0.5 * wy * DT, 0.5 * wz * DT)))
        # Still: learn the gyro bias (never moves the ready pose).
        gm = math.sqrt(gx * gx + gy * gy + gz * gz)
        if gm < STILL_DPS and 0.9 < an < 1.1:
            self.still_run.append((gx, gy, gz))
            if len(self.still_run) >= STILL_S * W.RATE_HZ:
                n = len(self.still_run)
                if gm < 4.0:
                    self.bias = [sum(s[i] for s in self.still_run) / n for i in range(3)]
                self.still = True
                self.still_run.clear()
        else:
            self.still_run.clear()
            self.still = False

    def start_calibration(self) -> None:
        self.calib_step = "center"
        self.ready = False

    def _calibrate(self) -> None:
        if self.calib_step == "done" or not self.still:
            return
        h = self.heading()
        if self.calib_step == "center":
            self.q_ref = self.q
            self.heading_s = 0.0
            self.calib_step = "left"
        elif self.calib_step == "left" and abs(h) > 12:
            self.left_deg = h
            self.calib_step = "right"
        elif self.calib_step == "right" and abs(h) > 12 and (h > 0) != (self.left_deg > 0):
            self.right_deg = h
            self.calib_step = "done"
            self.ready = True
        self.still = False

    def calib_prompt(self) -> str | None:
        return {"center": "Hold the paddle still in your ready position, pointing at the table",
                "left": "Now point the paddle to the LEFT side of the table and hold it still",
                "right": "Now point it to the RIGHT side and hold it still"}.get(self.calib_step)

    def heading(self) -> float:
        q_rel = _qmul(self.q, _qconj(self.q_ref))   # world-frame rotation since the ready pose
        return self.invert * _heading(q_rel)

    def point_x(self, dt: float, court_half: float = 1.1) -> float | None:
        """Where the paddle points, as a sideways court position, from your calibrated
        left and right; None until calibrated."""
        if not self.ready:
            return None
        k = min(1.0, dt / 0.04)
        self.heading_s = _wrap(self.heading_s + _wrap(self.heading() - self.heading_s) * k)
        h = self.heading_s
        if abs(h) < POINT_DEADZONE_DEG:
            return 0.0
        if (h > 0) == (self.left_deg > 0):
            edge, side = self.left_deg, -1.0
        else:
            edge, side = self.right_deg, 1.0
        frac = (abs(h) - POINT_DEADZONE_DEG) / max(1.0, abs(edge) - POINT_DEADZONE_DEG)
        return side * min(1.0, frac) * court_half

    # ---- Swings -----------------------------------------------------------------
    EMIT_AFTER = 30      # samples after onset (150 ms, just past contact): report the swing then

    def _detect(self, gx, gy, gz, board_to_pc) -> SwingFeatures | None:
        mag = math.sqrt(gx * gx + gy * gy + gz * gz)
        out = None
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
            self._capturing = True
            self._remaining = W.POST_SAMPLES - W.ONSET_COUNT
            self._emit_in = self.EMIT_AFTER - (W.ONSET_COUNT - 1)
            self._onset_index = self.ring[-1][0] - (W.ONSET_COUNT - 1)
            self._above = 0
        return None

    def _features(self, board_to_pc) -> SwingFeatures:
        ring = list(self.ring)
        onset_pos = next((i for i, r in enumerate(ring) if r[0] == self._onset_index), len(ring) - self.EMIT_AFTER)
        win = ring[max(0, onset_pos - W.PRE_SAMPLES):]
        onset_pos = min(onset_pos, W.PRE_SAMPLES)
        lin = max(r[3] for r in win)
        dps = max(math.sqrt(r[2][3] ** 2 + r[2][4] ** 2 + r[2][5] ** 2) for r in win)
        a = max(0.0, min(1.0, (lin - SOFT_LIN_G) / (FULL_LIN_G - SOFT_LIN_G)))
        b = max(0.0, min(1.0, (dps - SOFT_DPS) / (FULL_DPS - SOFT_DPS)))
        power = 0.7 * a + 0.3 * b
        contact = min(len(win) - 1, onset_pos + 24)          # about 120 ms after onset
        turn = _wrap(win[contact][4] - win[max(0, onset_pos - 10)][4])
        t_onset = win[onset_pos][1]
        f = SwingFeatures(lin, dps, power, lin < SOFT_LIN_G, turn, board_to_pc(t_onset))
        self.last = f
        return f
