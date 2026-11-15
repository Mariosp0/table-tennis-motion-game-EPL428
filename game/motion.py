"""Swing analysis from the board's raw 200 Hz stream.

What one sensor on the paddle can and cannot tell (checked with the motion
test in data/checks/motion_test): it reliably tells *which* stroke, *when* and
*how hard*, because each stroke rotates the paddle about its own axis; it
cannot tell where the hand is (reaching left or right barely changes the
paddle's heading, and the ready pose itself varies as much as left vs right).
So the game uses the board for the stroke and moves the player's feet itself.

For each swing this module reports, about 150 ms after the onset:
- power: peak linear acceleration (gravity removed, 70%) and rotation (30%);
  a wrist flick under 1.6 g is "too soft",
- the stroke, recognised from the player's own example swings
  (game/stroke_id.py) until the board's CNN is trained,
- the paddle's turn during the swing, used for direction (more across the
  body than usual = cross-court).
It also counts swing onsets as soon as they happen, so the game can start the
swing animation at once.
"""
from __future__ import annotations

import json
import math
from collections import deque
from dataclasses import dataclass

from common import windowing as W
from .stroke_id import TEMPLATES, StrokeId, features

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


class MotionTracker:
    EMIT_AFTER = 30            # report the swing 150 ms after onset, just past contact

    def __init__(self) -> None:
        self.q = (1.0, 0.0, 0.0, 0.0)
        self.strokes = StrokeId()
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

    def feed(self, samples, board_to_pc) -> list[SwingFeatures]:
        """samples: (index, t_ms, ax, ay, az, gx, gy, gz) in g and dps."""
        out = []
        for idx, t_ms, ax, ay, az, gx, gy, gz in samples:
            self._update(ax, ay, az, gx, gy, gz)
            g = _gravity_body(self.q)
            lin = math.sqrt((ax - g[0]) ** 2 + (ay - g[1]) ** 2 + (az - g[2]) ** 2)
            self.ring.append((idx, t_ms, (ax, ay, az, gx, gy, gz), lin, _heading(self.q)))
            f = self._detect(gx, gy, gz, board_to_pc)
            if f:
                out.append(f)
        return out

    def _update(self, ax, ay, az, gx, gy, gz) -> None:
        b = self.bias
        wx, wy, wz = math.radians(gx - b[0]), math.radians(gy - b[1]), math.radians(gz - b[2])
        an = math.sqrt(ax * ax + ay * ay + az * az)
        if 0.85 < an < 1.15:                         # correct towards gravity when not accelerating
            vx, vy, vz = _gravity_body(self.q)
            wx += KP * (ay * vz - az * vy) / an
            wy += KP * (az * vx - ax * vz) / an
            wz += KP * (ax * vy - ay * vx) / an
        self.q = _qnorm(_qmul(self.q, (1.0, 0.5 * wx * DT, 0.5 * wy * DT, 0.5 * wz * DT)))

    def _detect(self, gx, gy, gz, board_to_pc) -> SwingFeatures | None:
        """Same onset rules as the board (common/windowing.py)."""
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
            self.new_onsets += 1
        return None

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
        # Stroke from the player's examples: the window up to 150 ms after onset is enough
        # for the rotation axis; features() wants 250 ms, so pad with the last sample.
        raw = [r[2] for r in win]
        raw += [raw[-1]] * max(0, onset_pos + 50 - len(raw))
        guess = self.strokes.classify(features(raw, self.bias, onset_pos))
        cls, conf = guess if guess else (None, 0.0)
        f = SwingFeatures(lin, dps, 0.7 * a + 0.3 * b, lin < SOFT_LIN_G, turn,
                          board_to_pc(win[onset_pos][1]), cls, conf)
        self.last = f
        return f
