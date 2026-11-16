"""Drawing: cameras, the arena and crowd, the players, the ball and the HUD.

Views (V cycles them):
- Behind: a third-person camera above and behind your own player (default),
- Close: the first-person view with only your arm and paddle,
- Top-down: the plan's top view.
Replays use a side camera like a TV broadcast.

Everything is drawn through view.project(x, y, z) -> (screen x, screen y, depth),
so all views share the drawing code. Static parts (arena, barriers, table, net)
are pre-rendered per camera position and cached.
"""
from __future__ import annotations

import math
import random

import pygame

from . import physics as ph
from .career import PLAYER_LOOK, RIVALS, Look
from .figures import FigureDrawer, Pose, portrait
from .link import KEY_HELP
from .match import REACH_M, STRETCH_M, Match

# Palette
BG_TOP = (14, 20, 40)
BG_BOTTOM = (34, 44, 74)
HALL_FLOOR = (40, 50, 82)
COURT = (168, 70, 58)           # sports-hall court surface around the table
COURT_LINE = (190, 92, 78)
WALL = (28, 36, 64)
STAND = (34, 40, 66)
STAND_EDGE = (52, 62, 98)
BARRIER = (24, 60, 130)
BARRIER_ALT = (30, 76, 160)
BARRIER_TOP = (90, 150, 240)
BARRIER_TEXT = (220, 232, 255)
TABLE = (24, 92, 160)
TABLE_EDGE = (16, 60, 110)
TABLE_LINE = (236, 242, 250)
LEG = (20, 24, 32)
NET_FILL = (230, 235, 245, 60)
NET_TAPE = (245, 248, 252)
BALL = (255, 160, 60)
BALL_HI = (255, 232, 200)
BALL_STRIPE = (205, 110, 30)
PLAYER_RUBBER = PLAYER_LOOK.rubber
SKIN = PLAYER_LOOK.skin
SHIRT = PLAYER_LOOK.shirt
WHITE = (240, 244, 250)
DIM = (150, 160, 182)
CARD = (12, 16, 30, 190)
GREEN = (110, 230, 140)
AMBER = (245, 190, 80)
RED = (240, 100, 90)
CYAN = (90, 210, 240)
BALL_DRAW_SCALE = 1.9         # the real ball is tiny on screen; draw it a bit larger
PLAYER_Y = -0.62              # where you stand, behind your end line
BOT_Y = ph.TABLE_L + 0.62
DEFAULT_BOT_LOOK = Look((70, 82, 108), (40, 44, 60), (40, 40, 50), (205, 165, 130), (28, 30, 36))


def _mix(a, b, t):
    """Colour t of the way from a to b (opaque)."""
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


def _norm(v):
    n = math.sqrt(sum(c * c for c in v)) or 1.0
    return tuple(c / n for c in v)


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


class Camera3D:
    def __init__(self, w: int, h: int, eye, target, fov_deg: float, name: str, kind: str,
                 follow_eye: float = 0.0, follow_target: float = 0.0, cy: float = 0.52,
                 shoulder: float = 0.0) -> None:
        self.focal = (h / 2) / math.tan(math.radians(fov_deg) / 2)
        self.cx, self.cy = w / 2, h * cy
        self.base_eye, self.base_target = eye, target
        self.follow_eye, self.follow_target = follow_eye, follow_target
        self.name, self.kind = name, kind
        self.shoulder = shoulder          # sideways offset to look over the shoulder (x hand)
        self.hand = 1.0
        self.follow = None
        self.set_follow(0.0)

    def set_follow(self, x: float, hand: float | None = None) -> bool:
        """Pan with the player. Returns True when the camera moved (static layers change)."""
        q = round(x / 0.03) * 0.03 if (self.follow_eye or self.follow_target) else 0.0
        if hand is not None and hand != self.hand:
            self.hand, self.follow = hand, None
        if q == self.follow:
            return False
        self.follow = q
        e, t = self.base_eye, self.base_target
        self.eye = (e[0] + q * self.follow_eye - self.shoulder * self.hand, e[1], e[2])
        target = (t[0] + q * self.follow_target, t[1], t[2])
        self.f = _norm(tuple(a - b for a, b in zip(target, self.eye)))
        self.r = _norm(_cross(self.f, (0, 0, 1)))
        self.u = _cross(self.r, self.f)
        return True

    def project(self, x: float, y: float, z: float):
        d = (x - self.eye[0], y - self.eye[1], z - self.eye[2])
        depth = _dot(d, self.f)
        if depth < 0.05:
            return None
        return (self.cx + self.focal * _dot(d, self.r) / depth,
                self.cy - self.focal * _dot(d, self.u) / depth, depth)

    def size(self, metres: float, depth: float) -> float:
        return self.focal * metres / depth


class TopDown:
    name = "Top-down"
    kind = "top"
    follow = 0.0

    def __init__(self, w: int, h: int) -> None:
        self.s = (h - 150) / (ph.TABLE_L + 1.2)
        self.cx, self.cy = w / 2, h / 2 + 10

    def set_follow(self, x: float) -> bool:
        return False

    def project(self, x: float, y: float, z: float):
        zz = max(z, ph.FLOOR_Z)
        return (self.cx + x * self.s,
                self.cy + (ph.HALF_L - y) * self.s - max(0.0, zz) * self.s * 0.35,
                2.0 / (1.0 + 1.4 * max(0.0, zz)))

    def size(self, metres: float, depth: float) -> float:
        return metres * self.s * 2.0 / depth


class _ViewLabel:
    """Stands in for a camera in HUD-only mode: the HUD only shows the view's name."""

    def __init__(self, name: str, kind: str) -> None:
        self.name, self.kind = name, kind


class Renderer:
    def __init__(self, screen: pygame.Surface, hud_only: bool = False) -> None:
        """hud_only: draw only the HUD, menus and screens (onto a transparent overlay surface),
        for the 3D renderer (game/gl3d) which composites that surface over its own scene."""
        self.screen = screen
        self.w, self.h = screen.get_size()
        pygame.font.init()
        face = "segoeui,helveticaneue,arial"
        self.f_score = pygame.font.SysFont(face, 46, bold=True)
        self.f_big = pygame.font.SysFont(face, 64, bold=True)
        self.f_mid = pygame.font.SysFont(face, 26, bold=True)
        self.f_text = pygame.font.SysFont(face, 20)
        self.f_small = pygame.font.SysFont(face, 16)
        self.f_banner = pygame.font.SysFont("arialblack,arial", 22, bold=True)
        self.hud_only = hud_only
        if hud_only:
            self.views = []
            self.view_index = 0
            self._override = _ViewLabel("Behind", "third")
            self.flashes = []
            self.spin_angle = 0.0
            self.excite = 0.0
            self.t = 0.0
            return
        w, h = self.w, self.h
        self.views = [
            Camera3D(w, h, (0.0, -4.35, 1.62), (0.0, 1.75, -0.38), 44, "Behind", "third",
                     follow_eye=0.85, follow_target=0.45, cy=0.40, shoulder=0.62),
            Camera3D(w, h, (0.0, -2.6, 1.45), (0.0, 1.3, -0.1), 40, "Close", "first",
                     follow_eye=0.55, follow_target=0.275),
            TopDown(w, h),
        ]
        self.replay_cam = Camera3D(w, h, (3.7, ph.HALF_L - 0.9, 1.25), (0.0, ph.HALF_L, -0.25), 46,
                                   "Replay", "replay")
        self.view_index = 0
        self._override = None                 # the replay camera while a replay plays
        self.flashes: list[list] = []          # [x, y, z, age]
        self.spin_angle = 0.0
        self.excite = 0.0                      # crowd excitement 0..1, decays
        self.t = 0.0
        self.gradient = pygame.Surface((w, h))
        for yy in range(h):
            t = yy / h
            c = tuple(int(BG_TOP[i] + (BG_BOTTOM[i] - BG_TOP[i]) * t) for i in range(3))
            pygame.draw.line(self.gradient, c, (0, yy), (w, yy))
        self.layer = pygame.Surface((w, h), pygame.SRCALPHA)     # reused every frame
        self.body_layer = pygame.Surface((w, h), pygame.SRCALPHA)
        self.crowd = self._make_crowd()
        self._cache: dict = {}
        self._build_static()

    def _fresh(self, surf=None) -> pygame.Surface:
        surf = surf or self.layer
        surf.fill((0, 0, 0, 0))
        return surf

    # ---- Views and static layers -----------------------------------------------------
    @property
    def view(self):
        return self._override or self.views[self.view_index]

    def toggle_view(self) -> None:
        self.view_index = (self.view_index + 1) % len(self.views)
        self._build_static()

    def _pts(self, pts3):
        pts = [self.view.project(*p) for p in pts3]
        if any(p is None for p in pts):
            return None
        return [(p[0], p[1]) for p in pts]

    def _poly(self, surf, color, pts3, width=0):
        pts = self._pts(pts3)
        if pts:
            pygame.draw.polygon(surf, color, pts, width)

    def _line(self, surf, color, a, b, width=1):
        pa, pb = self.view.project(*a), self.view.project(*b)
        if pa and pb:
            pygame.draw.line(surf, color, pa[:2], pb[:2], width)

    def _ring(self, surf, color, x, y, z, radius, width=2, n=24):
        pts = self._pts([(x + radius * math.cos(2 * math.pi * i / n), y + radius * math.sin(2 * math.pi * i / n), z)
                         for i in range(n)])
        if pts:
            pygame.draw.polygon(surf, color, pts, width)

    def _glow(self, surf, p, r, color, steps=((2.4, 18), (1.6, 35), (1.0, 90))):
        for k, a in steps:
            g = pygame.Surface((int(r * k * 2) + 2, int(r * k * 2) + 2), pygame.SRCALPHA)
            pygame.draw.circle(g, (*color, a), (g.get_width() / 2, g.get_height() / 2), r * k)
            surf.blit(g, (p[0] - g.get_width() / 2, p[1] - g.get_height() / 2))

    def _make_crowd(self):
        """Seated spectators on tiered stands behind the far barrier and at the sides."""
        rng = random.Random(428)
        shirts = [(230, 80, 80), (80, 150, 230), (250, 200, 70), (90, 200, 130), (240, 240, 245), (170, 100, 220),
                  (250, 140, 60), (60, 70, 90), (230, 110, 170), (60, 190, 200)]
        skins = [(238, 200, 165), (215, 170, 130), (180, 130, 95), (140, 95, 65), (100, 70, 50)]
        people = []
        fz = ph.FLOOR_Z
        for row in range(5):
            y = 6.75 + row * 0.62
            z = fz + 0.28 + row * 0.40
            x = -5.8
            while x < 5.8:
                if rng.random() > 0.14:
                    people.append((x + rng.uniform(-0.06, 0.06), y, z, rng.choice(shirts), rng.choice(skins),
                                   rng.uniform(0, 6.3), rng.random()))
                x += 0.44
        for side in (-1, 1):
            for row in range(4):
                xx = side * (4.25 + row * 0.62)
                z = fz + 0.28 + row * 0.40
                y = -1.6
                while y < 5.7:
                    if rng.random() > 0.18:
                        people.append((xx, y + rng.uniform(-0.05, 0.05), z, rng.choice(shirts), rng.choice(skins),
                                       rng.uniform(0, 6.3), rng.random()))
                    y += 0.46
        return people

    def _arena_bg(self, far) -> None:
        fz = ph.FLOOR_Z
        self._poly(far, WALL, [(-12, 10.4, fz), (12, 10.4, fz), (12, 10.4, 5), (-12, 10.4, 5)])
        # Light panels high on the back wall, and the ceiling lights
        for lx in (-6, -3, 0, 3, 6):
            self._poly(far, (48, 60, 100), [(lx - 1.1, 10.35, 3.0), (lx + 1.1, 10.35, 3.0), (lx + 1.1, 10.35, 3.6),
                                           (lx - 1.1, 10.35, 3.6)])
        for lx in (-3.0, -1.0, 1.0, 3.0):
            for ly in (0.4, 3.4):
                p = self.view.project(lx, ly, 3.4)
                if p:
                    self._glow(far, p, self.view.size(0.28, p[2]), (255, 246, 225))
        # Hall floor, then the court around the table with its border line
        self._poly(far, HALL_FLOOR, [(-12, -5, fz), (12, -5, fz), (12, 10.4, fz), (-12, 10.4, fz)])
        self._poly(far, COURT, [(-3.5, -2.4, fz), (3.5, -2.4, fz), (3.5, 6.0, fz), (-3.5, 6.0, fz)])
        for i in range(-6, 7):
            self._line(far, COURT_LINE, (i * 0.5, -2.4, fz), (i * 0.5, 6.0, fz))
        self._poly(far, (235, 238, 245), [(-3.4, -2.3, fz), (3.4, -2.3, fz), (3.4, 5.9, fz), (-3.4, 5.9, fz)], 2)
        # A soft pool of light on the court under the table
        p = self.view.project(0, ph.HALF_L, fz)
        if p:
            r = self.view.size(2.2, p[2])
            pool = pygame.Surface((int(r * 2.4), int(r * 1.2)), pygame.SRCALPHA)
            for k in range(6, 0, -1):
                pygame.draw.ellipse(pool, (255, 236, 200, 9), pool.get_rect().inflate(-pool.get_width() * (6 - k) / 7,
                                                                                         -pool.get_height() * (6 - k) / 7))
            far.blit(pool, pool.get_rect(center=p[:2]))
        # Tiered stands (each row a step), behind the far barrier and at the sides
        for row in range(5):
            y0, z0 = 6.45 + row * 0.62, fz + row * 0.40
            self._poly(far, STAND, [(-6.2, y0, z0 + 0.4), (6.2, y0, z0 + 0.4), (6.2, y0 + 0.62, z0 + 0.4),
                                    (-6.2, y0 + 0.62, z0 + 0.4)])
            self._poly(far, STAND_EDGE, [(-6.2, y0, z0), (6.2, y0, z0), (6.2, y0, z0 + 0.4), (-6.2, y0, z0 + 0.4)])
        for side in (-1, 1):
            for row in range(4):
                x0, z0 = side * (3.95 + row * 0.62), fz + row * 0.40
                x1 = x0 + side * 0.62
                self._poly(far, STAND, [(x0, -2.2, z0 + 0.4), (x1, -2.2, z0 + 0.4), (x1, 6.2, z0 + 0.4),
                                        (x0, 6.2, z0 + 0.4)])
                self._poly(far, STAND_EDGE, [(x0, -2.2, z0), (x0, 6.2, z0), (x0, 6.2, z0 + 0.4), (x0, -2.2, z0 + 0.4)])

    def _barriers(self, surf) -> None:
        fz, bh = ph.FLOOR_Z, 0.7
        for i in range(-7, 7):
            x0, x1 = i * 0.5, i * 0.5 + 0.5
            col = BARRIER if i % 2 else BARRIER_ALT
            self._poly(surf, col, [(x0, 6.0, fz), (x1, 6.0, fz), (x1, 6.0, fz + bh), (x0, 6.0, fz + bh)])
            self._poly(surf, BARRIER_TOP, [(x0, 6.0, fz + bh - 0.06), (x1, 6.0, fz + bh - 0.06), (x1, 6.0, fz + bh),
                                           (x0, 6.0, fz + bh)])
        for sx in (-3.5, 3.5):
            for j in range(0, 17):
                y0, y1 = -2.4 + j * 0.5, -1.9 + j * 0.5
                col = BARRIER if j % 2 else BARRIER_ALT
                self._poly(surf, col, [(sx, y0, fz), (sx, y1, fz), (sx, y1, fz + bh), (sx, y0, fz + bh)])
                self._poly(surf, BARRIER_TOP, [(sx, y0, fz + bh - 0.06), (sx, y1, fz + bh - 0.06), (sx, y1, fz + bh),
                                               (sx, y0, fz + bh)])
        p = self.view.project(0, 6.0, fz + 0.35)
        if p and self.view.kind != "replay":
            img = self.f_banner.render("EPL428  ·  TABLE TENNIS MOTION GAME", True, BARRIER_TEXT)
            sc = self.view.size(0.24, p[2]) / img.get_height()
            img = pygame.transform.smoothscale(img, (int(img.get_width() * sc), int(img.get_height() * sc)))
            surf.blit(img, img.get_rect(center=p[:2]))

    def _build_static(self) -> None:
        key = (id(self.view), self.view.follow, getattr(self.view, "hand", 1.0))
        if key in self._cache:
            self.far, self.barriers, self.table, self.net = self._cache[key]
            return
        w, h = self.w, self.h
        far = self.gradient.copy()
        W2, L, fz = ph.TABLE_W / 2, ph.TABLE_L, ph.FLOOR_Z
        barriers = pygame.Surface((w, h), pygame.SRCALPHA)
        is3d = self.view.kind != "top"
        if is3d:
            self._arena_bg(far)
            self._barriers(barriers)
        else:
            self._poly(far, COURT, [(-1.7, -1.1, fz), (1.7, -1.1, fz), (1.7, L + 1.1, fz), (-1.7, L + 1.1, fz)])

        table = pygame.Surface((w, h), pygame.SRCALPHA)
        th = 0.035
        if is3d:
            for lx, ly in ((-W2 + 0.15, 0.3), (W2 - 0.15, 0.3), (-W2 + 0.15, L - 0.3), (W2 - 0.15, L - 0.3)):
                self._line(table, LEG, (lx, ly, -th), (lx, ly, fz), 6)
            self._poly(table, TABLE_EDGE, [(-W2, 0, 0), (W2, 0, 0), (W2, 0, -th), (-W2, 0, -th)])
            self._poly(table, TABLE_EDGE, [(W2, 0, 0), (W2, L, 0), (W2, L, -th), (W2, 0, -th)])
            self._poly(table, TABLE_EDGE, [(-W2, 0, 0), (-W2, L, 0), (-W2, L, -th), (-W2, 0, -th)])
            self._poly(table, TABLE_EDGE, [(-W2, L, 0), (W2, L, 0), (W2, L, -th), (-W2, L, -th)])
        self._poly(table, TABLE, [(-W2, 0, 0), (W2, 0, 0), (W2, L, 0), (-W2, L, 0)])
        lw = 3 if not is3d else 2
        self._poly(table, TABLE_LINE, [(-W2, 0, 0), (W2, 0, 0), (W2, L, 0), (-W2, L, 0)], lw)
        self._line(table, TABLE_LINE, (0, 0, 0), (0, L, 0), 1)

        net = pygame.Surface((w, h), pygame.SRCALPHA)
        xo = W2 + ph.NET_OVERHANG
        self._poly(net, NET_FILL, [(-xo, ph.HALF_L, 0), (xo, ph.HALF_L, 0), (xo, ph.HALF_L, ph.NET_H),
                                   (-xo, ph.HALF_L, ph.NET_H)])
        if is3d:
            for i in range(25):
                x = -xo + 2 * xo * i / 24
                self._line(net, (220, 226, 240, 70), (x, ph.HALF_L, 0), (x, ph.HALF_L, ph.NET_H))
            for zz in (0.04, 0.08, 0.12):
                self._line(net, (220, 226, 240, 70), (-xo, ph.HALF_L, zz), (xo, ph.HALF_L, zz))
        self._line(net, NET_TAPE, (-xo, ph.HALF_L, ph.NET_H), (xo, ph.HALF_L, ph.NET_H), 3)
        for x in (-xo, xo):
            self._line(net, (200, 205, 215), (x, ph.HALF_L, -0.03), (x, ph.HALF_L, ph.NET_H + 0.01), 4)
        self.far, self.barriers, self.table, self.net = far, barriers, table, net
        if len(self._cache) > 24:
            self._cache.clear()
        self._cache[key] = (far, barriers, table, net)

    # ---- Crowd -------------------------------------------------------------------
    def cheer(self, amount: float) -> None:
        self.excite = max(self.excite, min(1.0, amount))

    def _crowd(self, surf) -> None:
        v = self.view
        drawn = []
        for x, y, z, shirt, skin, phase, k in self.crowd:
            jump = self.excite * (0.5 + 0.5 * math.sin(self.t * 11 + phase)) * 0.09 if k < 0.75 else 0.0
            base = v.project(x, y, z + jump)
            if base:
                drawn.append((base[2], x, y, z + jump, shirt, skin, k))
        drawn.sort(key=lambda d: -d[0])
        for depth, x, y, z, shirt, skin, k in drawn:
            b = v.project(x, y, z)
            t = v.project(x, y, z + 0.36)
            hd = v.project(x, y, z + 0.5)
            if not (b and t and hd):
                continue
            wpx = max(2, int(v.size(0.26, depth)))
            pygame.draw.line(surf, _mix(shirt, (10, 12, 20), 0.15), b[:2], t[:2], wpx)
            if self.excite > 0.45 and k < 0.5:     # arms up
                a = v.size(0.18, depth)
                pygame.draw.line(surf, skin, (t[0] - wpx * 0.4, t[1]), (t[0] - wpx * 0.6, t[1] - a), max(1, wpx // 4))
                pygame.draw.line(surf, skin, (t[0] + wpx * 0.4, t[1]), (t[0] + wpx * 0.6, t[1] - a), max(1, wpx // 4))
            pygame.draw.circle(surf, skin, hd[:2], max(1.5, v.size(0.11, depth)))

    # ---- Dynamic objects -----------------------------------------------------------
    @staticmethod
    def _ground_z(x, y, z):
        on_table = abs(x) <= ph.TABLE_W / 2 and 0 <= y <= ph.TABLE_L and z >= 0
        return 0.0 if on_table else ph.FLOOR_Z

    def _shadow(self, surf, x, y, z):
        gz = self._ground_z(x, y, z)
        p = self.view.project(x, y, gz)
        if not p:
            return
        r = self.view.size(ph.BALL_R * BALL_DRAW_SCALE, p[2]) * (1.2 + 0.6 * max(0, z - gz))
        alpha = int(max(30, 120 - 90 * max(0, z - gz)))
        rect = pygame.Rect(0, 0, r * 2.2, r * 1.1)
        rect.center = (p[0], p[1])
        pygame.draw.ellipse(surf, (0, 0, 0, alpha), rect)

    def _ball(self, surf, x, y, z, glow=False):
        p = self.view.project(x, y, z)
        if not p:
            return
        r = max(3.0, self.view.size(ph.BALL_R * BALL_DRAW_SCALE, p[2]))
        if glow:
            pygame.draw.circle(surf, (255, 200, 120, 70), (p[0], p[1]), r * 2.2)
        pygame.draw.circle(surf, BALL, (p[0], p[1]), r)
        # A stripe that turns with the spin, so topspin and backspin are visible.
        a = self.spin_angle
        dx, dy = math.cos(a) * r * 0.85, math.sin(a) * r * 0.85
        pygame.draw.line(surf, BALL_STRIPE, (p[0] - dx, p[1] - dy), (p[0] + dx, p[1] + dy), max(1, int(r * 0.3)))
        pygame.draw.circle(surf, BALL_HI, (p[0] - r * 0.35, p[1] - r * 0.35), max(1.0, r * 0.32))

    def _trail(self, surf, trail):
        n = len(trail)
        for i, (x, y, z) in enumerate(trail):
            p = self.view.project(x, y, z)
            if not p:
                continue
            a = int(80 * (i + 1) / n)
            r = max(1.5, self.view.size(ph.BALL_R * BALL_DRAW_SCALE, p[2]) * (0.35 + 0.6 * i / n))
            pygame.draw.circle(surf, (255, 170, 80, a), (p[0], p[1]), r)

    def _paddle(self, surf, x, y, z, rubber, handle_dir, ghost=False):
        p = self.view.project(x, y, z)
        if not p:
            return
        r = self.view.size(0.08, p[2])
        if ghost:
            pygame.draw.circle(surf, (255, 255, 255, 110), (p[0], p[1]), r, 2)
            return
        hp = self.view.project(x + handle_dir * 0.07, y, z - 0.11)
        if hp:
            pygame.draw.line(surf, (150, 105, 60), (p[0], p[1]), hp[:2], max(3, int(r * 0.35)))
        pygame.draw.circle(surf, (20, 20, 24), (p[0], p[1]), r + 2)
        pygame.draw.circle(surf, rubber, (p[0], p[1]), r)
        # Sheen in an opaque, lighter rubber colour: a translucent colour drawn on an
        # alpha layer replaces the pixels instead of blending, which looked like a hole.
        pygame.draw.circle(surf, _mix(rubber, (255, 255, 255), 0.14), (p[0] - r * 0.3, p[1] - r * 0.3), r * 0.45)

    @staticmethod
    def _paddle_pos(sc, side: str, now: float):
        px, pz = sc.paddle[side]
        dx, dy, dz = sc.swing_offset(side, now)
        if side == "player":
            return px + dx, ph.Y_HIT["player"] - 0.06 + dy, pz + dz
        return px + dx, ph.Y_HIT["bot"] + 0.04 + dy, pz + dz

    @staticmethod
    def _crouch(sc, side: str) -> float:
        rallying = getattr(sc, "state", "rally") == "rally"
        return 0.09 if rallying and getattr(sc, "receiver", side) == side else 0.05 if rallying else 0.02

    def _bot(self, surf, sc, now: float):
        """The rival bot: a cartoon player facing you."""
        x = sc.body["bot"]
        look = sc.rival.look if getattr(sc, "rival", None) else DEFAULT_BOT_LOOK
        if self.view.kind == "top":
            p = self.view.project(x, BOT_Y - 0.1, 0)
            pygame.draw.circle(surf, look.shirt, (p[0], p[1]), self.view.size(0.2, p[2]))
            pygame.draw.circle(surf, look.hair, (p[0], p[1]), self.view.size(0.1, p[2]))
            self._paddle(surf, *self._paddle_pos(sc, "bot", now), look.rubber, 1)
            return
        skel = (getattr(sc, "skel", None) or {}).get("bot")
        if skel is not None:                     # the animated skeleton (game/anim.py)
            FigureDrawer(self.view, surf).skeleton(skel, look)
            return
        pose = Pose(x, BOT_Y, -1.0, self._paddle_pos(sc, "bot", now), now + 1.7, sc.body_v["bot"],
                    self._crouch(sc, "bot"), -1.0)
        FigureDrawer(self.view, surf).figure(pose, look, True, -1.0, -1.0)

    def _player(self, s, sc, now: float):
        """You: the cartoon player seen from behind (see-through body, solid paddle arm),
        the forearm and paddle in the close view, or a marker from above."""
        bx = sc.body["player"]
        hs = sc.hand_sign
        pos = self._paddle_pos(sc, "player", now)
        kind = self.view.kind
        skel = (getattr(sc, "skel", None) or {}).get("player")
        if kind in ("third", "replay") and skel is not None:
            body = self._fresh(self.body_layer)
            FigureDrawer(self.view, body).skeleton(skel, PLAYER_LOOK, False)
            body.set_alpha(185 if kind == "third" else 255)
            s.blit(body, (0, 0))
            body.set_alpha(None)
        elif kind in ("third", "replay"):
            pose = Pose(bx, PLAYER_Y, 1.0, pos, now, sc.body_v["player"], self._crouch(sc, "player"), hs,
                        dirs=getattr(sc, "paddle_dir", None))
            body = self._fresh(self.body_layer)
            fd = FigureDrawer(self.view, body)
            fd.figure(pose, PLAYER_LOOK, False, hs, 1.0, with_arm=False)
            body.set_alpha(150 if kind == "third" else 255)
            s.blit(body, (0, 0))
            body.set_alpha(None)
            FigureDrawer(self.view, s).paddle_arm(pose, PLAYER_LOOK, hs, 1.0)
        elif kind == "first":
            layer = self._fresh()
            p = self.view.project(*pos)
            if p:
                r = self.view.size(0.08, p[2])
                elbow = (p[0] + hs * max(110.0, r * 2.6), self.h + r * 1.2)
                self._held_paddle(layer, (p[0], p[1]), r, elbow, PLAYER_RUBBER, hs)
            s.blit(layer, (0, 0))
        else:
            layer = self._fresh()
            p = self.view.project(bx, -0.5, 0)
            pygame.draw.circle(layer, (*SHIRT, 200), p[:2], self.view.size(0.2, p[2]))
            self._paddle(layer, *pos, PLAYER_RUBBER, hs)
            s.blit(layer, (0, 0))

    def _held_paddle(self, surf, c, r, elbow, rubber, hs):
        """Shakehand grip in screen space: forearm, handle and blade in one line, the
        fingers wrapped round the handle and the thumb resting on the blade."""
        ux, uy = elbow[0] - c[0], elbow[1] - c[1]          # from the blade towards the elbow
        n = math.hypot(ux, uy) or 1.0
        ux, uy = ux / n, uy / n
        nx, ny = -uy, ux                                    # across the handle

        def at(along, across):
            return (c[0] + ux * along * r + nx * across * r, c[1] + uy * along * r + ny * across * r)

        def ellipse(along, across, a, b, steps=20):
            return [at(along + a * math.cos(t), across + b * math.sin(t))
                    for t in (2 * math.pi * i / steps for i in range(steps))]

        skin_dark = _mix(SKIN, (60, 35, 25), 0.35)
        skin_light = _mix(SKIN, (255, 230, 210), 0.25)
        wood, wood_dark = (178, 128, 74), (112, 76, 42)
        ts = -hs                                            # thumb side

        # Forearm: widens from the wrist towards the elbow (off screen, nearer the camera).
        we, ww = max(0.75, 40.0 / r), 0.40
        arm = [at(1.9, ww), at(1.9, -ww),
               (elbow[0] - nx * we * r, elbow[1] - ny * we * r), (elbow[0] + nx * we * r, elbow[1] + ny * we * r)]
        pygame.draw.polygon(surf, skin_dark, arm)
        inner = [at(1.95, ww - 0.06), at(1.95, -ww + 0.06),
                 (elbow[0] - nx * (we - 0.08) * r, elbow[1] - ny * (we - 0.08) * r),
                 (elbow[0] + nx * (we - 0.08) * r, elbow[1] + ny * (we - 0.08) * r)]
        pygame.draw.polygon(surf, SKIN, inner)

        # Blade: edge, rubber, sheen.
        pygame.draw.circle(surf, (20, 20, 24), c, r + max(2, r * 0.07))
        pygame.draw.circle(surf, rubber, c, r)
        pygame.draw.circle(surf, _mix(rubber, (255, 255, 255), 0.14), at(-0.3, 0.3 * ts), r * 0.42)

        # Handle, from the blade's edge to below the hand.
        hw = 0.17
        handle = [at(0.78, hw * 0.8), at(0.78, -hw * 0.8), at(1.85, -hw), at(1.85, hw)]
        pygame.draw.polygon(surf, wood_dark, handle)
        pygame.draw.polygon(surf, wood, [at(0.8, hw * 0.55), at(0.8, -hw * 0.55), at(1.83, -hw * 0.75), at(1.83, hw * 0.75)])

        # Fist round the handle.
        fist = ellipse(1.45, 0.0, 0.54, 0.52)
        pygame.draw.polygon(surf, skin_dark, fist)
        pygame.draw.polygon(surf, SKIN, ellipse(1.45, 0.0, 0.49, 0.47))
        # Fingers wrapping across the front of the handle (seen from the thumb's other side).
        for k, along in enumerate((1.12, 1.34, 1.56, 1.77)):
            half = 0.40 if 0 < k < 3 else 0.32
            pygame.draw.line(surf, skin_dark, at(along, -ts * half), at(along, ts * 0.06), max(1, int(r * 0.055)))
            pygame.draw.circle(surf, skin_light, at(along - 0.09, -ts * (half - 0.08)), max(1.5, r * 0.07))
        # Thumb: from the fist up along the handle, its tip resting on the blade.
        tw = max(3, int(r * 0.24))
        base, tip = at(1.25, ts * 0.38), at(0.58, ts * 0.18)
        pygame.draw.line(surf, skin_dark, base, tip, tw + 3)
        pygame.draw.circle(surf, skin_dark, tip, (tw + 3) / 2)
        pygame.draw.line(surf, SKIN, base, tip, tw)
        pygame.draw.circle(surf, SKIN, tip, tw / 2)
        pygame.draw.circle(surf, skin_light, at(0.66, ts * 0.12), max(1.5, tw * 0.22))

    def _markers(self, surf, m: Match, now: float, far: bool):
        """Recent bounce marks and the predicted landing spot of the ball in the air."""
        for x, y, t in m.bounce_marks:
            if (y > ph.HALF_L) != far or not (abs(x) <= ph.TABLE_W / 2 and 0 <= y <= ph.TABLE_L):
                continue
            age = now - t
            if age < 2.5:
                self._ring(surf, (255, 255, 255, int(110 * (1 - age / 2.5))), x, y, 0.001, 0.035, 2, 12)
        if m.landing and m.state == "rally":
            x, y, hitter = m.landing
            if (y > ph.HALF_L) != far:
                return
            pulse = 0.5 + 0.5 * math.sin(now * 10)
            if hitter == "bot":      # coming to you: where it will bounce
                self._ring(surf, (*AMBER, 200), x, y, 0.001, 0.07 + 0.015 * pulse, 3)
                self._ring(surf, (*AMBER, 120), x, y, 0.001, 0.03, 2, 12)
            else:                    # your shot: where it will land
                self._ring(surf, (*CYAN, 170), x, y, 0.001, 0.06, 2)

    def _hit_guide(self, surf, m: Match, now: float):
        """Where to meet the ball: ghost paddle, height line, reach colour, closing ring."""
        bx = m.body["player"]
        if m.pending is not None:
            p = self.view.project(*m.held_pos(now))
            if p:
                waited = (now - m.pending.contact_time) / m.max_wait
                r = self.view.size(0.06, p[2])
                pygame.draw.circle(surf, (255, 255, 255, int(160 * max(0, 1 - waited))), p[:2], r * (1 + waited), 3)
            return
        if m.predicted is None or m.state != "rally":
            return
        ideal, cb = m.predicted
        reach = abs(cb.x - bx)
        color = GREEN if reach <= STRETCH_M else AMBER if reach <= REACH_M else RED
        gz = 0.0       # table height, also behind the end line: a short, readable height cue
        top, bottom = self.view.project(cb.x, cb.y, cb.z), self.view.project(cb.x, cb.y, gz)
        if top and bottom:
            steps = 8
            for i in range(0, steps, 2):
                a = (top[0] + (bottom[0] - top[0]) * i / steps, top[1] + (bottom[1] - top[1]) * i / steps)
                b = (top[0] + (bottom[0] - top[0]) * (i + 1) / steps, top[1] + (bottom[1] - top[1]) * (i + 1) / steps)
                pygame.draw.line(surf, (*color, 150), a, b, 2)
        self._paddle(surf, cb.x, cb.y, cb.z, PLAYER_RUBBER, 1, ghost=True)
        if reach > REACH_M and top:
            self._text(surf, self.f_small, "move", color, (top[0], top[1] - 28), "center")
        # Closing ring: start the swing as it closes on the ball.
        left = ideal - now
        if -0.3 <= left <= 1.6 and top:
            base = self.view.size(0.06, top[2])
            r = base + max(0.0, left) * self.view.size(0.55, top[2])
            rc = GREEN if abs(left) <= 0.12 else AMBER if abs(left) <= 0.25 else WHITE
            alpha = 220 if left > 0 else int(220 * (1 + left / 0.3))
            pygame.draw.circle(surf, (*rc, max(0, alpha)), top[:2], r, 3)

    def _reach_band(self, surf, m: Match):
        """Your reach: green inside, amber when stretching. On the floor round your feet in
        the view from behind, as a rail behind your end line in the others."""
        bx = m.body["player"]
        if self.view.kind == "third":
            y, z, half = PLAYER_Y, ph.FLOOR_Z + 0.002, 0.07
        else:
            y, z, half = -0.34, 0.0, 0.03
        for lo, hi, col in ((-REACH_M, -STRETCH_M, (*AMBER, 70)), (-STRETCH_M, STRETCH_M, (*GREEN, 60)),
                            (STRETCH_M, REACH_M, (*AMBER, 70))):
            self._poly(surf, col, [(bx + lo, y - half, z), (bx + hi, y - half, z), (bx + hi, y + half, z),
                                   (bx + lo, y + half, z)])
        if self.view.kind != "third":
            self._poly(surf, (*SHIRT, 230), [(bx - 0.06, y - 0.05, z), (bx + 0.06, y - 0.05, z), (bx, y + 0.07, z)])

    # ---- HUD -------------------------------------------------------------------
    def _text(self, surf, font, text, color, pos, anchor="topleft", alpha=255):
        img = font.render(text, True, color[:3])
        if alpha < 255:
            img.set_alpha(alpha)
        rect = img.get_rect(**{anchor: pos})
        surf.blit(img, rect)
        return rect

    def _card(self, rect, color=CARD):
        card = pygame.Surface(rect.size, pygame.SRCALPHA)
        pygame.draw.rect(card, color, card.get_rect(), border_radius=14)
        self.screen.blit(card, rect.topleft)

    def _bar(self, x, y, w, value, color):
        pygame.draw.rect(self.screen, (40, 48, 70), (x, y, w, 8), border_radius=4)
        pygame.draw.rect(self.screen, color, (x, y, max(4, w * max(0.0, min(1.0, value))), 8), border_radius=4)

    def _hud(self, m: Match, now: float, input_status: str, keyboard: bool, held_power: float):
        s = self.screen
        opp = m.rival.name.upper() if m.rival else "BOT"
        rect = pygame.Rect(18, 14, 350, 74)
        self._card(rect)
        self._text(s, self.f_score, f"{m.score['player']}", WHITE, (rect.centerx - 34, rect.centery), "midright")
        self._text(s, self.f_score, ":", DIM, (rect.centerx, rect.centery - 3), "center")
        self._text(s, self.f_score, f"{m.score['bot']}", WHITE, (rect.centerx + 34, rect.centery), "midleft")
        self._text(s, self.f_mid, "YOU", DIM, (rect.left + 22, rect.centery), "midleft")
        self._text(s, self.f_mid, opp, m.rival.look.shirt if m.rival else DIM, (rect.right - 22, rect.centery),
                   "midright")
        dot_x = rect.left + 11 if m.server == "player" else rect.right - 11
        pygame.draw.circle(s, BALL, (dot_x, rect.centery), 5)
        move = "assist" if m.auto_move else "A/D move"
        sub = pygame.Rect(rect.left, rect.bottom + 4, rect.width, 26)
        self._card(sub)
        self._text(s, self.f_small, f"{m.level.name}  ·  rally {m.rally}  ·  {move}", DIM, (sub.left + 14, sub.centery),
                   "midleft")

        fb = m.feedback
        if fb and now - fb.time < 1.4:
            a = int(255 * min(1.0, 2.2 - (now - fb.time) / 1.4 * 1.6))
            self._text(s, self.f_big, fb.text, fb.color, (self.w // 2, self.h - 250), "center", max(0, a))
            if fb.sub:
                self._text(s, self.f_text, fb.sub, WHITE, (self.w // 2, self.h - 205), "center", max(0, a))

        bn = m.banner
        if bn and m.state == "point" and now - bn.time < 1.5:
            text = bn.text.replace("BOT", opp) if m.rival else bn.text
            self._text(s, self.f_big, text, bn.color, (self.w // 2, self.h // 2 - 120), "center")
            self._text(s, self.f_mid, bn.sub, WHITE, (self.w // 2, self.h // 2 - 66), "center")

        if m.state == "serve" and m.server == "player":
            self._text(s, self.f_mid, "Your serve: swing a forehand", WHITE, (self.w // 2, self.h - 150), "center")
        elif m.state == "serve":
            who = m.rival.name if m.rival else "Bot"
            self._text(s, self.f_text, f"{who} serves...", DIM, (self.w // 2, self.h - 150), "center")

        rect = pygame.Rect(18, self.h - 132, 300, 114)
        self._card(rect)
        self._text(s, self.f_small, "LAST STROKE", DIM, (rect.left + 16, rect.top + 12))
        if m.last_effort:
            self._text(s, self.f_small, m.last_effort, AMBER, (rect.right - 16, rect.top + 12), "topright")
        if m.last_stroke:
            name, conf, power = m.last_stroke
            self._text(s, self.f_mid, name, WHITE, (rect.left + 16, rect.top + 30))
            self._text(s, self.f_small, f"Confidence {conf * 100:.0f}%", DIM, (rect.left + 16, rect.top + 66))
            self._bar(rect.left + 150, rect.top + 72, 132, conf, GREEN if conf >= 0.6 else RED)
            self._text(s, self.f_small, f"Power {power * 100:.0f}%", DIM, (rect.left + 16, rect.top + 88))
            self._bar(rect.left + 150, rect.top + 94, 132, power, AMBER)
        else:
            self._text(s, self.f_text, "No swing yet", DIM, (rect.left + 16, rect.top + 36))

        rect = pygame.Rect(self.w - 318, self.h - 132, 300, 114)
        self._card(rect)
        self._text(s, self.f_small, "INPUT", DIM, (rect.left + 16, rect.top + 12))
        self._text(s, self.f_text, input_status, WHITE, (rect.left + 16, rect.top + 30))
        if keyboard:
            for i, (k, label) in enumerate(KEY_HELP):
                col, row = i % 2, i // 2
                self._text(s, self.f_small, f"{k}  {label}", DIM, (rect.left + 16 + col * 140, rect.top + 58 + row * 18))
        elif getattr(m, "motion_mode", False):
            self._text(s, self.f_small, "Your swing sends the ball: direction, pace,", DIM, (rect.left + 16, rect.top + 58))
            self._text(s, self.f_small, "spin (brush up = topspin, cut down = backspin)", DIM, (rect.left + 16, rect.top + 76))
        else:
            self._text(s, self.f_small, "Swing your stroke as the ring closes", DIM, (rect.left + 16, rect.top + 58))
            self._text(s, self.f_small, "Swing harder = faster, deeper ball", DIM, (rect.left + 16, rect.top + 76))

        if keyboard and held_power > 0:
            self._bar(self.w // 2 - 120, self.h - 40, 240, held_power, AMBER)

        help_img = self.f_small.render(f"V camera ({self.view.name})   P pause   Esc menu", True, DIM)
        hr = help_img.get_rect(topright=(self.w - 30, 22))
        self._card(hr.inflate(24, 14))
        s.blit(help_img, hr)

    # ---- Frame ------------------------------------------------------------------
    def _scene(self, sc, now: float, dt: float, guides: bool) -> None:
        """Arena, crowd, players, table, ball. sc is the Match, or a replay frame."""
        s = self.screen
        b = sc.ball
        s.blit(self.far, (0, 0))
        if self.view.kind != "top":
            self._crowd(s)
            s.blit(self.barriers, (0, 0))
        self._bot(s, sc, now)
        s.blit(self.table, (0, 0))

        far_side = b.y > ph.HALF_L
        far = self._fresh()
        if guides:
            self._markers(far, sc, now, far=True)
        self._trail(far, [p for p in sc.trail if p[1] > ph.HALF_L])
        if far_side:
            self._shadow(far, b.x, b.y, b.z)
            self._ball(far, b.x, b.y, b.z)
        s.blit(far, (0, 0))
        s.blit(self.net, (0, 0))

        near = self._fresh()
        if guides:
            self._markers(near, sc, now, far=False)
            self._reach_band(near, sc)
            self._hit_guide(near, sc, now)
        self._trail(near, [p for p in sc.trail if p[1] <= ph.HALF_L])
        if not far_side:
            self._shadow(near, b.x, b.y, b.z)
        for f in self.flashes:
            p = self.view.project(f[0], f[1], f[2])
            if p:
                r = self.view.size(0.05 + f[3] * 0.6, p[2])
                pygame.draw.circle(near, (255, 240, 200, int(200 * (1 - f[3] / 0.3))), p[:2], r, 3)
            f[3] += dt
        self.flashes = [f for f in self.flashes if f[3] < 0.3]
        s.blit(near, (0, 0))
        self._player(s, sc, now)
        if not far_side:
            self._ball(s, b.x, b.y, b.z, glow=False)

    def _tick(self, b, dt: float, events) -> None:
        self.t += dt
        self.excite = max(0.0, self.excite - dt * 0.35)
        self.spin_angle += dt * (6 + 30 * abs(b.spin) + 1.5 * b.speed_h()) * (1 if b.spin >= 0 else -1)
        for kind, x, y, z in events:
            if kind == "hit":
                self.flashes.append([x, y, z, 0.0])

    def draw(self, m: Match, now: float, dt: float, input_status: str, keyboard: bool, held_power: float,
             hud: bool = True) -> None:
        if self.view.set_follow(m.body["player"], m.hand_sign):
            self._build_static()
        self._tick(m.ball, dt, m.events)
        self._scene(m, now, dt, guides=True)
        if hud:
            self._hud(m, now, input_status, keyboard, held_power)

    def draw_replay(self, frame, now: float, dt: float, progress: float, title: str) -> None:
        """One frame of a slow-motion replay from the side camera."""
        self._override = self.replay_cam
        self._build_static()
        self._tick(frame.ball, dt, [])
        self._scene(frame, now, dt, guides=False)
        self._override = None
        self._build_static()
        self.replay_overlay(progress, title)

    def replay_overlay(self, progress: float, title: str) -> None:
        """Letterbox bars, REPLAY label, title and progress bar over a replay frame."""
        s = self.screen
        bar = int(self.h * 0.09)
        pygame.draw.rect(s, (0, 0, 0), (0, 0, self.w, bar))
        pygame.draw.rect(s, (0, 0, 0), (0, self.h - bar, self.w, bar))
        if int(self.t * 2) % 2 == 0:
            pygame.draw.circle(s, RED, (40, bar // 2), 8)
        self._text(s, self.f_mid, "REPLAY", WHITE, (58, bar // 2), "midleft")
        self._text(s, self.f_text, title, AMBER, (self.w // 2, bar // 2), "center")
        self._text(s, self.f_small, "any key or swing to skip", DIM, (self.w - 24, self.h - bar // 2), "midright")
        pygame.draw.rect(s, (60, 70, 100), (0, self.h - bar - 4, self.w, 4))
        pygame.draw.rect(s, AMBER, (0, self.h - bar - 4, int(self.w * progress), 4))

    # ---- Screens ------------------------------------------------------------------
    def dim(self, alpha=160):
        d = pygame.Surface((self.w, self.h), pygame.SRCALPHA)
        d.fill((8, 10, 20, alpha))
        self.screen.blit(d, (0, 0))

    def menu(self, sel: int, profile, input_name: str, board_status: str, assist: bool) -> None:
        s = self.screen
        self.dim(175)
        cx = self.w // 2
        self._text(s, self.f_big, "TABLE TENNIS", WHITE, (cx, 70), "center")
        self._text(s, self.f_mid, "the board is the paddle", BALL, (cx, 116), "center")

        # Rival ladder
        rect = pygame.Rect(0, 0, 1000, 300)
        rect.midtop = (cx, 150)
        self._card(rect)
        self._text(s, self.f_small, "RIVALS   (Left / Right to choose)", DIM, (rect.left + 28, rect.top + 16))
        self._text(s, self.f_small, f"YOUR SKILL  {profile.rating}    ·    {profile.wins} W  {profile.losses} L",
                   AMBER, (rect.right - 28, rect.top + 16), "topright")
        n = len(RIVALS)
        slot = (rect.width - 56) / n
        for i, rv in enumerate(RIVALS):
            x = rect.left + 28 + slot * i + slot / 2
            locked = not profile.unlocked(i)
            if i == sel:
                pygame.draw.rect(s, (60, 120, 200), (x - slot / 2 + 4, rect.top + 44, slot - 8, 150), border_radius=12)
            portrait(s, (x, rect.top + 98), 46 if i == sel else 38, rv.look, locked)
            name = "???" if locked else rv.name
            self._text(s, self.f_text if i == sel else self.f_small, name, WHITE if i == sel else DIM,
                       (x, rect.top + 160), "center")
            if rv.key in profile.beaten:
                self._text(s, self.f_small, "beaten", GREEN, (x, rect.top + 180), "center")
        rv = RIVALS[sel]
        if profile.unlocked(sel):
            self._text(s, self.f_mid, rv.name, rv.look.shirt, (rect.left + 28, rect.top + 210))
            self._text(s, self.f_text, rv.style, WHITE, (rect.left + 28, rect.top + 248))
            self._text(s, self.f_text, f"Skill {rv.rating}", DIM, (rect.right - 28, rect.top + 214), "topright")
        else:
            self._text(s, self.f_mid, "Locked", DIM, (rect.left + 28, rect.top + 210))
            self._text(s, self.f_text, f"Beat {RIVALS[sel - 1].name} to unlock.", WHITE, (rect.left + 28, rect.top + 248))

        rect2 = pygame.Rect(0, 0, 1000, 190)
        rect2.midtop = (cx, rect.bottom + 16)
        self._card(rect2)

        def row(y, title, items, x0):
            self._text(s, self.f_small, title, DIM, (x0, y))
            for i, (label, on) in enumerate(items):
                r = pygame.Rect(x0 + i * 150, y + 24, 138, 42)
                pygame.draw.rect(s, (60, 120, 200) if on else (36, 44, 66), r, border_radius=10)
                self._text(s, self.f_text, label, WHITE, r.center, "center")

        y = rect2.top + 20
        row(y, "INPUT", [(f"{key}  {name}", name == input_name)
                         for key, name in (("K", "Keyboard"), ("B", "Board"), ("D", "Demo"))], rect2.left + 28)
        row(y, "MOVEMENT  (M)", [("Keys  A/D", not assist), ("Assist", assist)], rect2.left + 560)
        if input_name == "Board":
            self._text(s, self.f_small, board_status, DIM, (rect2.left + 28, y + 80))
            live = "on" if getattr(self, "paddle_live", False) else "not calibrated"
            self._text(s, self.f_small, f"C  calibrate live paddle   (live paddle: {live})", AMBER,
                       (rect2.left + 560, y + 80))
        self._text(s, self.f_mid, "Enter  to play", GREEN if profile.unlocked(sel) else DIM,
                   (cx, rect2.bottom - 36), "center")
        self._text(s, self.f_small, "Swing as the ring closes: early = cross-court, late = down the line, "
                   "power = depth.   V camera.", DIM, (cx, rect2.bottom + 22), "center")

    def calibration(self, cal, dirs, preview: bool = True) -> None:
        """Live-paddle calibration screen, with a big preview of the paddle as the board sees it.
        preview=False leaves the paddle drawing out (the 3D renderer draws its own)."""
        s = self.screen
        self.dim(200)
        cx = self.w // 2
        self._text(s, self.f_big, "PADDLE CALIBRATION", WHITE, (cx, 110), "center")
        if cal.step == "hold":
            self._text(s, self.f_mid, "1.  Hold the paddle still in your ready pose,", WHITE, (cx, 200), "center")
            self._text(s, self.f_mid, "     face towards the screen", WHITE, (cx, 236), "center")
            self._bar(cx - 200, 280, 400, cal.hold_progress(), GREEN)
        elif cal.step == "push":
            self._text(s, self.f_mid, "2.  Now push the paddle once,", WHITE, (cx, 200), "center")
            self._text(s, self.f_mid, "     straight towards the screen", WHITE, (cx, 236), "center")
        else:
            self._text(s, self.f_mid, "Done! The paddle on screen now follows yours.", GREEN, (cx, 210), "center")
            self._text(s, self.f_text, "Turn and tilt it to check.", DIM, (cx, 246), "center")
        if cal.msg:
            self._text(s, self.f_text, cal.msg, AMBER, (cx, 320), "center")
        # Preview: the live paddle seen from behind, as in the game.
        if dirs is not None:
            n, h = dirs
            if preview:
                c = (0.0, 0.0, 0.25)
                pose = Pose(0.0, -0.6, 1.0, c, self.t, 0.0, 0.0, 1.0, dirs=dirs)
                prev = Camera3D(self.w, self.h, (0.0, -0.75, 0.38), c, 40, "Preview", "third", cy=0.68)
                FigureDrawer(prev, s).paddle(pose, PLAYER_RUBBER, 1.0, 1.0)
            self._text(s, self.f_small, f"face  x {n[0]:+.2f}  y {n[1]:+.2f}  z {n[2]:+.2f}", DIM,
                       (cx, self.h - 60), "center")
        else:
            self._text(s, self.f_small, "(the paddle preview appears after calibration)", DIM, (cx, self.h * 0.68), "center")
        self._text(s, self.f_small, "Esc to cancel", DIM, (cx, self.h - 30), "center")

    def paused(self) -> None:
        self.dim(140)
        self._text(self.screen, self.f_big, "PAUSED", WHITE, (self.w // 2, self.h // 2 - 20), "center")
        self._text(self.screen, self.f_text, "P to resume   Esc for menu", DIM, (self.w // 2, self.h // 2 + 30), "center")

    def game_over(self, m: Match, result=None) -> None:
        s = self.screen
        self.dim(170)
        win = m.winner == "player"
        cx = self.w // 2
        opp = m.rival.name.upper() if m.rival else "BOT"
        self._text(s, self.f_big, "YOU WIN" if win else f"{opp} WINS", GREEN if win else RED, (cx, 130), "center")
        self._text(s, self.f_score, f"{m.score['player']} : {m.score['bot']}", WHITE, (cx, 200), "center")
        y = 238
        if result is not None:
            d = result.new - result.old
            col = GREEN if d >= 0 else RED
            self._text(s, self.f_mid, f"Skill  {result.old}  ->  {result.new}   ({'+' if d >= 0 else ''}{d})", col,
                       (cx, y + 12), "center")
            y += 40
            if result.unlocked:
                self._text(s, self.f_text, f"New rival unlocked: {result.unlocked.name}", AMBER, (cx, y + 8), "center")
                y += 34
        st = m.stats
        attempts = st.hits + st.misses
        avg = sum(st.timing_abs_ms) / len(st.timing_abs_ms) if st.timing_abs_ms else 0
        rows = [("Returns", f"{st.hits} of {attempts}"),
                ("Clean hits", f"{st.clean}"), ("Weak hits", f"{st.weak}"),
                ("Average timing error", f"{avg:.0f} ms"), ("Longest rally", f"{st.longest_rally} shots")]
        rect = pygame.Rect(0, 0, 420, 40 + 34 * len(rows))
        rect.midtop = (cx, y + 30)
        self._card(rect)
        for i, (k, v) in enumerate(rows):
            yy = rect.top + 22 + i * 34
            self._text(s, self.f_text, k, DIM, (rect.left + 28, yy))
            self._text(s, self.f_text, v, WHITE, (rect.right - 28, yy), "topright")
        self._text(s, self.f_mid, "Enter  play again     M  menu", WHITE, (cx, rect.bottom + 50), "center")
