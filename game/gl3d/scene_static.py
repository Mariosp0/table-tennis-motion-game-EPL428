"""The static scene: hall, court, barriers, stands, table and net posts, and the
crowd's seat positions. Built once into a single vertex buffer."""
from __future__ import annotations

import math
import random

from .. import physics as ph
from .meshes import StaticBuilder

FZ = ph.FLOOR_Z
W2, L = ph.TABLE_W / 2, ph.TABLE_L

HALL_FLOOR = (44, 54, 88)
COURT = (172, 72, 58)
COURT_STRIPE = (184, 84, 68)
COURT_LINE = (238, 240, 246)
WALL = (30, 38, 66)
WALL_PANEL = (40, 52, 92)
CEILING = (18, 22, 38)
LIGHT_PANEL = (255, 246, 228)
STAND_TOP = (40, 46, 74)
STAND_FACE = (58, 68, 108)
SEAT = (54, 92, 170)
BARRIER = (26, 64, 140)
BARRIER_ALT = (34, 82, 170)
BARRIER_TOP = (110, 165, 245)
TABLE_TOP = (22, 88, 158)
TABLE_EDGE = (14, 52, 98)
TABLE_LINE = (240, 244, 250)
FRAME = (34, 38, 48)
POST = (200, 205, 215)

BARRIER_H = 0.72
FAR_BARRIER_Y = 6.0
SIDE_BARRIER_X = 3.5
NEAR_COURT_Y = -2.4
FAR_ROWS = 7
SIDE_ROWS = 6
ROW_D, ROW_H = 0.62, 0.40
CEILING_Z = 7.2


def build_static() -> tuple[StaticBuilder, StaticBuilder]:
    """(near, far): near = table, posts, barriers, court and hall floor; far = stands, walls, ceiling.
    Drawn near first (then the crowd, then far) so hidden fragments are rejected early."""
    b = StaticBuilder()
    _table(b)
    _barriers(b)
    # Court: floor panels in two shades (one layer, no overdraw), then the hall floor round it
    for i in range(-7, 7):
        x0, x1 = i * 0.5, i * 0.5 + 0.5
        col = COURT if i % 2 else COURT_STRIPE
        b.quad((x0, NEAR_COURT_Y, FZ), (x1, NEAR_COURT_Y, FZ), (x1, FAR_BARRIER_Y, FZ), (x0, FAR_BARRIER_Y, FZ),
               (0, 0, 1), col, 0.12)
    X, Y0, Y1 = SIDE_BARRIER_X, NEAR_COURT_Y, FAR_BARRIER_Y
    for (xa, ya, xb, yb) in ((-14, -8, 14, Y0), (-14, Y1, 14, 13), (-14, Y0, -X, Y1), (X, Y0, 14, Y1)):
        b.quad((xa, ya, FZ), (xb, ya, FZ), (xb, yb, FZ), (xa, yb, FZ), (0, 0, 1), HALL_FLOOR, 0.05)
    # Boundary line round the court
    z = FZ + 0.003
    m, w = 0.12, 0.05
    x0, x1, y0, y1 = -SIDE_BARRIER_X + m, SIDE_BARRIER_X - m, NEAR_COURT_Y + m, FAR_BARRIER_Y - m
    for (a, c) in (((x0, y0), (x1, y0 + w)), ((x0, y1 - w), (x1, y1)), ((x0, y0), (x0 + w, y1)), ((x1 - w, y0), (x1, y1))):
        b.quad((a[0], a[1], z), (c[0], a[1], z), (c[0], c[1], z), (a[0], c[1], z), (0, 0, 1), COURT_LINE, 0.1)

    f = StaticBuilder()
    _stands(f)
    _walls(f)
    return b, f


def _walls(b: StaticBuilder) -> None:
    # Walls and ceiling
    top = CEILING_Z
    b.quad((-14, 12.5, FZ), (14, 12.5, FZ), (14, 12.5, top), (-14, 12.5, top), (0, -1, 0), WALL, 0.02)
    for sx in (-1, 1):
        x = sx * 9.0
        b.quad((x, -8, FZ), (x, 13, FZ), (x, 13, top), (x, -8, top), (-sx, 0, 0), WALL, 0.02)
    b.quad((-14, -8, top), (14, -8, top), (14, 13, top), (-14, 13, top), (0, 0, -1), CEILING, 0.0)
    # Wall panels and lights high on the back wall
    for lx in (-7.0, -3.5, 0.0, 3.5, 7.0):
        b.quad((lx - 1.4, 12.45, 3.0), (lx + 1.4, 12.45, 3.0), (lx + 1.4, 12.45, 4.1), (lx - 1.4, 12.45, 4.1),
               (0, -1, 0), WALL_PANEL, 0.05, 0.25)
    # Ceiling light fixtures over the court
    for lx in (-2.6, 0.0, 2.6):
        for ly in (-0.6, 1.37, 3.4):
            hz = CEILING_Z - 0.05
            b.box((lx - 0.5, ly - 0.22, hz - 0.08), (lx + 0.5, ly + 0.22, hz), (60, 64, 78), 0.1)
            b.quad((lx - 0.45, ly + 0.19, hz - 0.081), (lx + 0.45, ly + 0.19, hz - 0.081),
                   (lx + 0.45, ly - 0.19, hz - 0.081), (lx - 0.45, ly - 0.19, hz - 0.081), (0, 0, -1),
                   LIGHT_PANEL, 0.0, 6.0)


def _stands(b: StaticBuilder) -> None:
    # Tiered stands behind the far barrier and at the sides
    for r in range(FAR_ROWS):
        y0 = FAR_BARRIER_Y + 0.45 + r * ROW_D
        z1 = FZ + ROW_H * (r + 1)
        b.box((-7.6, y0, FZ), (7.6, y0 + ROW_D, z1), STAND_FACE, 0.05, top=STAND_TOP, skip=("-z",))
    for sx in (-1, 1):
        for r in range(SIDE_ROWS):
            xa = sx * (SIDE_BARRIER_X + 0.45 + r * ROW_D)
            xb = xa + sx * ROW_D
            z1 = FZ + ROW_H * (r + 1)
            lo = (min(xa, xb), NEAR_COURT_Y - 0.4, FZ)
            hi = (max(xa, xb), FAR_BARRIER_Y + 0.45, z1)
            b.box(lo, hi, STAND_FACE, 0.05, top=STAND_TOP, skip=("-z",))


def _barriers(b: StaticBuilder) -> None:
    # Barriers (court surrounds)
    t = 0.035
    for i in range(-7, 7):
        x0, x1 = i * 0.5, i * 0.5 + 0.5
        col = BARRIER if i % 2 else BARRIER_ALT
        b.box((x0, FAR_BARRIER_Y, FZ), (x1, FAR_BARRIER_Y + t, FZ + BARRIER_H - 0.06), col, 0.25)
        b.box((x0, FAR_BARRIER_Y, FZ + BARRIER_H - 0.06), (x1, FAR_BARRIER_Y + t, FZ + BARRIER_H), BARRIER_TOP, 0.3)
    for sx in (-1, 1):
        x = sx * SIDE_BARRIER_X
        for j in range(17):
            y0, y1 = NEAR_COURT_Y + j * 0.5, NEAR_COURT_Y + (j + 1) * 0.5
            col = BARRIER if j % 2 else BARRIER_ALT
            lo, hi = (min(x, x + sx * t), y0, FZ), (max(x, x + sx * t), y1, FZ + BARRIER_H - 0.06)
            b.box(lo, hi, col, 0.25)
            b.box((lo[0], y0, FZ + BARRIER_H - 0.06), (hi[0], y1, FZ + BARRIER_H), BARRIER_TOP, 0.3)


def _table(b: StaticBuilder) -> None:
    # Table: top, edges, white lines, frame, legs
    th = 0.03
    b.box((-W2, 0.0, -th), (W2, L, 0.0), TABLE_EDGE, 0.15, top=TABLE_TOP)
    lz = 0.0006
    lw = 0.02
    for (xa, ya, xb, yb) in ((-W2, 0, W2, lw), (-W2, L - lw, W2, L), (-W2, 0, -W2 + lw, L), (W2 - lw, 0, W2, L),
                             (-0.0015, 0, 0.0015, L)):
        b.quad((xa, ya, lz), (xb, ya, lz), (xb, yb, lz), (xa, yb, lz), (0, 0, 1), TABLE_LINE, 0.2)
    # under-frame
    b.box((-W2 + 0.06, 0.12, -th - 0.05), (W2 - 0.06, 0.16, -th), FRAME, 0.2)
    b.box((-W2 + 0.06, L - 0.16, -th - 0.05), (W2 - 0.06, L - 0.12, -th), FRAME, 0.2)
    b.box((-W2 + 0.06, 0.12, -th - 0.05), (-W2 + 0.10, L - 0.12, -th), FRAME, 0.2)
    b.box((W2 - 0.10, 0.12, -th - 0.05), (W2 - 0.06, L - 0.12, -th), FRAME, 0.2)
    for lx in (-W2 + 0.18, W2 - 0.18):
        for ly in (0.32, L - 0.32):
            b.box((lx - 0.025, ly - 0.025, FZ + 0.06), (lx + 0.025, ly + 0.025, -th - 0.02), FRAME, 0.3)
            b.box((lx - 0.06, ly - 0.06, FZ), (lx + 0.06, ly + 0.06, FZ + 0.06), (24, 26, 32), 0.2)
        b.box((lx - 0.02, 0.32, FZ + 0.25), (lx + 0.02, L - 0.32, FZ + 0.29), FRAME, 0.2)
    # Net posts and clamps
    xo = W2 + ph.NET_OVERHANG
    for sx in (-1, 1):
        x = sx * xo
        b.box((x - 0.012, ph.HALF_L - 0.02, -0.035), (x + 0.012, ph.HALF_L + 0.02, ph.NET_H + 0.012), POST, 0.4)
        b.box((min(x, sx * W2), ph.HALF_L - 0.03, -0.05), (max(x, sx * W2), ph.HALF_L + 0.03, -0.03), POST, 0.4)
    # Net tape along the top
    b.box((-xo, ph.HALF_L - 0.004, ph.NET_H - 0.014), (xo, ph.HALF_L + 0.004, ph.NET_H + 0.002), (246, 248, 252), 0.3)


def crowd_seats(seed: int = 428):
    """(x, y, z, yaw, shirt rgb, skin rgb, phase, k) for every spectator."""
    rng = random.Random(seed)
    shirts = [(230, 80, 80), (80, 150, 230), (250, 200, 70), (90, 200, 130), (240, 240, 245), (170, 100, 220),
              (250, 140, 60), (60, 70, 90), (230, 110, 170), (60, 190, 200), (200, 60, 60), (40, 100, 200)]
    skins = [(238, 200, 165), (215, 170, 130), (180, 130, 95), (140, 95, 65), (100, 70, 50)]
    out = []
    for r in range(FAR_ROWS):
        y = FAR_BARRIER_Y + 0.45 + r * ROW_D + 0.36
        z = FZ + ROW_H * (r + 1)
        x = -7.2
        while x < 7.2:
            if rng.random() > 0.12:
                out.append((x + rng.uniform(-0.05, 0.05), y, z, math.pi, rng.choice(shirts), rng.choice(skins),
                            rng.uniform(0, 6.283), rng.random()))
            x += 0.5
    for sx in (-1, 1):
        for r in range(SIDE_ROWS):
            x = sx * (SIDE_BARRIER_X + 0.45 + r * ROW_D + 0.36)
            z = FZ + ROW_H * (r + 1)
            y = NEAR_COURT_Y - 0.2
            while y < FAR_BARRIER_Y + 0.3:
                if rng.random() > 0.15:
                    yaw = math.pi / 2 if sx > 0 else -math.pi / 2     # face the court (towards x = 0)
                    out.append((x, y + rng.uniform(-0.05, 0.05), z, yaw, rng.choice(shirts), rng.choice(skins),
                                rng.uniform(0, 6.283), rng.random()))
                y += 0.5
    return out
