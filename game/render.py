"""Drawing: a 3D camera behind the player (default) or the plan's top-down view.

Everything is drawn through view.project(x, y, z) -> (screen x, screen y, depth),
so both views share all drawing code. Static parts (arena, table, net) are
pre-rendered and rebuilt only when the camera moves.
"""
from __future__ import annotations

import math

import pygame

from . import physics as ph
from .link import KEY_HELP
from .match import MAX_WAIT_S, REACH_M, STRETCH_M, Match

# Palette
BG_TOP = (10, 14, 28)
BG_BOTTOM = (26, 32, 54)
FLOOR = (52, 34, 40)            # sports-hall floor, dark red
FLOOR_LINE = (64, 44, 50)
WALL = (18, 22, 40)
BARRIER = (22, 46, 104)
BARRIER_TOP = (60, 110, 200)
BARRIER_TEXT = (170, 200, 245)
TABLE = (24, 92, 160)
TABLE_EDGE = (16, 60, 110)
TABLE_LINE = (236, 242, 250)
LEG = (20, 24, 32)
NET_FILL = (230, 235, 245, 60)
NET_TAPE = (245, 248, 252)
BALL = (255, 160, 60)
BALL_HI = (255, 232, 200)
BALL_STRIPE = (205, 110, 30)
PLAYER_RUBBER = (214, 48, 58)
BOT_RUBBER = (28, 30, 36)
BOT_BODY = (70, 82, 108)
BOT_VISOR = (90, 220, 240)
SKIN = (196, 150, 120)
SHIRT = (40, 120, 200)
WHITE = (240, 244, 250)
DIM = (150, 160, 182)
CARD = (12, 16, 30, 190)
GREEN = (110, 230, 140)
AMBER = (245, 190, 80)
RED = (240, 100, 90)
CYAN = (90, 210, 240)
BALL_DRAW_SCALE = 1.9         # the real ball is tiny on screen; draw it a bit larger


def _norm(v):
    n = math.sqrt(sum(c * c for c in v)) or 1.0
    return tuple(c / n for c in v)


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


class Camera3D:
    name = "3D"
    EYE = (0.0, -2.6, 1.45)
    TARGET = (0.0, 1.3, -0.1)

    def __init__(self, w: int, h: int) -> None:
        fov = math.radians(40)
        self.focal = (h / 2) / math.tan(fov / 2)
        self.cx, self.cy = w / 2, h * 0.52
        self.follow = None
        self.set_follow(0.0)

    def set_follow(self, x: float) -> bool:
        """Pan with the player. Returns True when the static layers need a rebuild."""
        q = round(x * 0.55 / 0.02) * 0.02          # quantised so the scene is not rebuilt every frame
        if q == self.follow:
            return False
        self.follow = q
        self.eye = (self.EYE[0] + q, self.EYE[1], self.EYE[2])
        target = (self.TARGET[0] + q * 0.5, self.TARGET[1], self.TARGET[2])
        self.f = _norm(tuple(t - e for t, e in zip(target, self.eye)))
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


class Renderer:
    def __init__(self, screen: pygame.Surface) -> None:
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
        self.views = [Camera3D(self.w, self.h), TopDown(self.w, self.h)]
        self.view_index = 0
        self.flashes: list[list] = []          # [x, y, z, age]
        self.spin_angle = 0.0
        self.gradient = pygame.Surface((self.w, self.h))
        for yy in range(self.h):
            t = yy / self.h
            c = tuple(int(BG_TOP[i] + (BG_BOTTOM[i] - BG_TOP[i]) * t) for i in range(3))
            pygame.draw.line(self.gradient, c, (0, yy), (self.w, yy))
        self.layer = pygame.Surface((self.w, self.h), pygame.SRCALPHA)   # reused every frame
        self._build_static()

    def _fresh(self) -> pygame.Surface:
        self.layer.fill((0, 0, 0, 0))
        return self.layer

    # ---- Static layers -----------------------------------------------------------
    @property
    def view(self):
        return self.views[self.view_index]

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

    def _arena(self, far) -> None:
        fz = ph.FLOOR_Z
        self._poly(far, WALL, [(-6, 7.5, fz), (6, 7.5, fz), (6, 7.5, 4), (-6, 7.5, 4)])
        for zz in (1.4, 2.4):
            self._poly(far, (30, 38, 66), [(-6, 7.5, zz), (6, 7.5, zz), (6, 7.5, zz + 0.08), (-6, 7.5, zz + 0.08)])
        for lx in (-3.5, -1.2, 1.2, 3.5):
            p = self.view.project(lx, 7.45, 3.1)
            if p:
                r = self.view.size(0.35, p[2])
                for k, a in ((2.4, 18), (1.6, 35), (1.0, 90)):
                    glow = pygame.Surface((int(r * k * 2) + 2, int(r * k * 2) + 2), pygame.SRCALPHA)
                    pygame.draw.circle(glow, (255, 245, 220, a), (glow.get_width() / 2, glow.get_height() / 2), r * k)
                    far.blit(glow, (p[0] - glow.get_width() / 2, p[1] - glow.get_height() / 2))
        self._poly(far, FLOOR, [(-6, -2.2, fz), (6, -2.2, fz), (6, 7.5, fz), (-6, 7.5, fz)])
        for i in range(-12, 13):
            self._line(far, FLOOR_LINE, (i * 0.5, -2.2, fz), (i * 0.5, 7.5, fz))
        # Barriers (court surrounds) behind the bot and at the sides
        bh = 0.7
        for i in range(-7, 7):
            x0, x1 = i * 0.5, i * 0.5 + 0.5
            self._poly(far, BARRIER, [(x0, 6.0, fz), (x1, 6.0, fz), (x1, 6.0, fz + bh), (x0, 6.0, fz + bh)])
            self._poly(far, BARRIER_TOP, [(x0, 6.0, fz + bh - 0.06), (x1, 6.0, fz + bh - 0.06), (x1, 6.0, fz + bh),
                                          (x0, 6.0, fz + bh)])
            self._line(far, (14, 30, 70), (x0, 6.0, fz), (x0, 6.0, fz + bh), 1)
        for sx in (-3.5, 3.5):
            for j in range(0, 16):
                y0, y1 = -2.0 + j * 0.5, -1.5 + j * 0.5
                self._poly(far, BARRIER, [(sx, y0, fz), (sx, y1, fz), (sx, y1, fz + bh), (sx, y0, fz + bh)])
                self._poly(far, BARRIER_TOP, [(sx, y0, fz + bh - 0.06), (sx, y1, fz + bh - 0.06), (sx, y1, fz + bh),
                                              (sx, y0, fz + bh)])
        p = self.view.project(0, 6.0, fz + 0.35)
        if p:
            img = self.f_banner.render("EPL428  ·  TABLE TENNIS MOTION GAME", True, BARRIER_TEXT)
            sc = self.view.size(0.22, p[2]) / img.get_height()
            img = pygame.transform.smoothscale(img, (int(img.get_width() * sc), int(img.get_height() * sc)))
            far.blit(img, img.get_rect(center=p[:2]))

    def _build_static(self) -> None:
        w, h = self.w, self.h
        far = self.gradient.copy()
        W2, L, fz = ph.TABLE_W / 2, ph.TABLE_L, ph.FLOOR_Z
        if isinstance(self.view, Camera3D):
            self._arena(far)
        else:
            self._poly(far, FLOOR, [(-1.7, -1.1, fz), (1.7, -1.1, fz), (1.7, L + 1.1, fz), (-1.7, L + 1.1, fz)])
        self.far = far

        table = pygame.Surface((w, h), pygame.SRCALPHA)
        th = 0.035
        if isinstance(self.view, Camera3D):
            for lx, ly in ((-W2 + 0.15, 0.3), (W2 - 0.15, 0.3), (-W2 + 0.15, L - 0.3), (W2 - 0.15, L - 0.3)):
                self._line(table, LEG, (lx, ly, -th), (lx, ly, fz), 6)
            self._poly(table, TABLE_EDGE, [(-W2, 0, 0), (W2, 0, 0), (W2, 0, -th), (-W2, 0, -th)])
            self._poly(table, TABLE_EDGE, [(W2, 0, 0), (W2, L, 0), (W2, L, -th), (W2, 0, -th)])
            self._poly(table, TABLE_EDGE, [(-W2, 0, 0), (-W2, L, 0), (-W2, L, -th), (-W2, 0, -th)])
        self._poly(table, TABLE, [(-W2, 0, 0), (W2, 0, 0), (W2, L, 0), (-W2, L, 0)])
        lw = 3 if isinstance(self.view, TopDown) else 2
        self._poly(table, TABLE_LINE, [(-W2, 0, 0), (W2, 0, 0), (W2, L, 0), (-W2, L, 0)], lw)
        self._line(table, TABLE_LINE, (0, 0, 0), (0, L, 0), 1)
        self.table = table

        net = pygame.Surface((w, h), pygame.SRCALPHA)
        xo = W2 + ph.NET_OVERHANG
        self._poly(net, NET_FILL, [(-xo, ph.HALF_L, 0), (xo, ph.HALF_L, 0), (xo, ph.HALF_L, ph.NET_H),
                                   (-xo, ph.HALF_L, ph.NET_H)])
        if isinstance(self.view, Camera3D):
            for i in range(25):
                x = -xo + 2 * xo * i / 24
                self._line(net, (220, 226, 240, 70), (x, ph.HALF_L, 0), (x, ph.HALF_L, ph.NET_H))
            for zz in (0.04, 0.08, 0.12):
                self._line(net, (220, 226, 240, 70), (-xo, ph.HALF_L, zz), (xo, ph.HALF_L, zz))
        self._line(net, NET_TAPE, (-xo, ph.HALF_L, ph.NET_H), (xo, ph.HALF_L, ph.NET_H), 3)
        for x in (-xo, xo):
            self._line(net, (200, 205, 215), (x, ph.HALF_L, -0.03), (x, ph.HALF_L, ph.NET_H + 0.01), 4)
        self.net = net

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
        pygame.draw.circle(surf, (255, 255, 255, 40), (p[0] - r * 0.3, p[1] - r * 0.3), r * 0.45)

    def _bot(self, surf, m: Match, now: float):
        """A simple robot opponent."""
        x = m.body["bot"]
        if isinstance(self.view, TopDown):
            p = self.view.project(x, ph.TABLE_L + 0.5, 0)
            pygame.draw.circle(surf, BOT_BODY, (p[0], p[1]), self.view.size(0.2, p[2]))
            pygame.draw.circle(surf, BOT_VISOR, (p[0], p[1] + 4), self.view.size(0.07, p[2]))
            return
        y = ph.TABLE_L + 0.6
        a = self.view.project(x - 0.22, y, 0.40)
        b = self.view.project(x + 0.22, y, -0.40)
        if not (a and b):
            return
        torso = pygame.Rect(a[0], a[1], b[0] - a[0], b[1] - a[1])
        pygame.draw.rect(surf, BOT_BODY, torso, border_radius=int(torso.w * 0.3))
        pygame.draw.rect(surf, (88, 102, 132), torso.inflate(-torso.w * 0.5, -torso.h * 0.6).move(0, -torso.h * 0.12),
                         border_radius=6)
        hp = self.view.project(x, y, 0.60)
        if hp:
            r = self.view.size(0.12, hp[2])
            pygame.draw.circle(surf, BOT_BODY, hp[:2], r)
            pygame.draw.rect(surf, BOT_VISOR, (hp[0] - r * 0.7, hp[1] - r * 0.25, r * 1.4, r * 0.4), border_radius=5)

    def _bot_arm_and_paddle(self, surf, m: Match, now: float):
        x = m.body["bot"]
        px, pz = m.paddle["bot"]
        dx, dy, dz = m.swing_offset("bot", now)
        pos = (px + dx, ph.Y_HIT["bot"] + 0.04 + dy, pz + dz)
        if isinstance(self.view, Camera3D):
            sh = self.view.project(x - 0.2, ph.TABLE_L + 0.6, 0.32)
            pd = self.view.project(*pos)
            if sh and pd:
                pygame.draw.line(surf, (88, 102, 132), sh[:2], pd[:2], max(4, int(self.view.size(0.06, sh[2]))))
        self._paddle(surf, *pos, BOT_RUBBER, 1)

    def _player(self, s, m: Match, now: float):
        """Your body (see-through), arm and paddle, with the swing animation."""
        layer = self._fresh()
        bx = m.body["player"]
        hs = m.hand_sign
        if m.live is not None:
            self._live_paddle(layer, m)
            s.blit(layer, (0, 0))
            return
        px, pz = m.paddle["player"]
        dx, dy, dz = m.swing_offset("player", now)
        pos = (px + dx, ph.Y_HIT["player"] - 0.06 + dy, pz + dz)
        if isinstance(self.view, Camera3D):
            # The camera sits behind your head, so only the arm is drawn, coming up from below.
            grip = self.view.project(pos[0] + hs * 0.06, pos[1] - 0.02, pos[2] - 0.1)
            if grip:
                elbow = (grip[0] + hs * 140, self.h + 30)
                pygame.draw.line(layer, (*SKIN, 225), elbow, grip[:2], 30)
                pygame.draw.circle(layer, (*SKIN, 225), grip[:2], 16)
        else:
            p = self.view.project(bx, -0.5, 0)
            pygame.draw.circle(layer, (*SHIRT, 200), p[:2], self.view.size(0.2, p[2]))
        self._paddle(layer, *pos, PLAYER_RUBBER, hs)
        s.blit(layer, (0, 0))

    def _live_paddle(self, surf, m: Match):
        """The board's paddle, live: real face angle and handle direction from the sensor."""
        shoulder, c, n, u = m.live
        # Orthonormal frame in the paddle face: up the handle axis (u projected into the face) and across.
        d = sum(a * b for a, b in zip(u, n))
        up = tuple(a - d * b for a, b in zip(u, n))
        L = math.sqrt(sum(a * a for a in up)) or 1.0
        up = tuple(a / L for a in up)
        across = (n[1] * up[2] - n[2] * up[1], n[2] * up[0] - n[0] * up[2], n[0] * up[1] - n[1] * up[0])
        r = 0.08
        rim = [tuple(c[i] + r * (math.cos(t) * up[i] + 0.93 * math.sin(t) * across[i]) for i in range(3))
               for t in (2 * math.pi * k / 20 for k in range(20))]
        handle_a = tuple(c[i] + up[i] * r for i in range(3))
        handle_b = tuple(c[i] + up[i] * (r + 0.10) for i in range(3))
        pts = self._pts(rim)
        ha, hb = self.view.project(*handle_a), self.view.project(*handle_b)
        if isinstance(self.view, Camera3D) and hb:
            elbow = (hb[0] + m.hand_sign * 140, self.h + 30)
            pygame.draw.line(surf, (*SKIN, 225), elbow, hb[:2], 30)
            pygame.draw.circle(surf, (*SKIN, 225), hb[:2], 15)
        if ha and hb:
            pygame.draw.line(surf, (150, 105, 60), ha[:2], hb[:2], max(4, int(self.view.size(0.025, ha[2]))))
        if pts:
            # From behind you see the back of a face that points at the net: show it darker.
            facing_camera = n[1] < 0
            rubber = PLAYER_RUBBER if facing_camera else (150, 32, 40)
            pygame.draw.polygon(surf, (20, 20, 24), pts, 0)
            inner = [(cx + (px - cx) * 0.9, cy + (py - cy) * 0.9) for (px, py) in pts
                     for cx, cy in [(sum(q[0] for q in pts) / len(pts), sum(q[1] for q in pts) / len(pts))]]
            pygame.draw.polygon(surf, rubber, inner, 0)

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
            p = self.view.project(m.pending.ball.x, m.pending.ball.y, m.pending.ball.z)
            if p:
                waited = (now - m.pending.contact_time) / MAX_WAIT_S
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
        """Where you stand (shadow on the floor) and your reach: green inside, amber when stretching."""
        bx = m.body["player"]
        y, z = -0.34, 0.0      # a rail at table height behind your end line (the floor is off-screen)
        for lo, hi, col in ((-REACH_M, -STRETCH_M, (*AMBER, 60)), (-STRETCH_M, STRETCH_M, (*GREEN, 55)),
                            (STRETCH_M, REACH_M, (*AMBER, 60))):
            self._poly(surf, col, [(bx + lo, y - 0.03, z), (bx + hi, y - 0.03, z), (bx + hi, y + 0.03, z),
                                   (bx + lo, y + 0.03, z)])
        # You: a marker in the middle of the rail
        self._poly(surf, (*SHIRT, 230), [(bx - 0.06, y - 0.05, z), (bx + 0.06, y - 0.05, z), (bx, y + 0.07, z)])
        # Where the paddle points (board): a white tick your player runs towards
        if m.move_target is not None:
            t = m.move_target
            self._poly(surf, (255, 255, 255, 220), [(t - 0.015, y - 0.08, z), (t + 0.015, y - 0.08, z),
                                                    (t + 0.015, y + 0.08, z), (t - 0.015, y + 0.08, z)])

    # ---- HUD -------------------------------------------------------------------
    def _text(self, surf, font, text, color, pos, anchor="topleft", alpha=255):
        img = font.render(text, True, color[:3])
        if alpha < 255:
            img.set_alpha(alpha)
        rect = img.get_rect(**{anchor: pos})
        surf.blit(img, rect)
        return rect

    def _card(self, rect):
        card = pygame.Surface(rect.size, pygame.SRCALPHA)
        pygame.draw.rect(card, CARD, card.get_rect(), border_radius=14)
        self.screen.blit(card, rect.topleft)

    def _bar(self, x, y, w, value, color):
        pygame.draw.rect(self.screen, (40, 48, 70), (x, y, w, 8), border_radius=4)
        pygame.draw.rect(self.screen, color, (x, y, max(4, w * max(0.0, min(1.0, value))), 8), border_radius=4)

    def _hud(self, m: Match, now: float, input_status: str, keyboard: bool, held_power: float):
        s = self.screen
        rect = pygame.Rect(18, 14, 330, 74)
        self._card(rect)
        self._text(s, self.f_score, f"{m.score['player']}", WHITE, (rect.centerx - 34, rect.centery), "midright")
        self._text(s, self.f_score, ":", DIM, (rect.centerx, rect.centery - 3), "center")
        self._text(s, self.f_score, f"{m.score['bot']}", WHITE, (rect.centerx + 34, rect.centery), "midleft")
        self._text(s, self.f_mid, "YOU", DIM, (rect.left + 22, rect.centery), "midleft")
        self._text(s, self.f_mid, "BOT", DIM, (rect.right - 22, rect.centery), "midright")
        dot_x = rect.left + 11 if m.server == "player" else rect.right - 11
        pygame.draw.circle(s, BALL, (dot_x, rect.centery), 5)
        move = "assist" if m.auto_move else "A/D move"
        self._text(s, self.f_small, f"{m.level.name}  ·  rally {m.rally}  ·  {move}", DIM, (rect.left + 6, rect.bottom + 6))

        fb = m.feedback
        if fb and now - fb.time < 1.4:
            a = int(255 * min(1.0, 2.2 - (now - fb.time) / 1.4 * 1.6))
            self._text(s, self.f_big, fb.text, fb.color, (self.w // 2, self.h - 250), "center", max(0, a))
            if fb.sub:
                self._text(s, self.f_text, fb.sub, WHITE, (self.w // 2, self.h - 205), "center", max(0, a))

        bn = m.banner
        if bn and m.state == "point" and now - bn.time < 1.5:
            self._text(s, self.f_big, bn.text, bn.color, (self.w // 2, self.h // 2 - 120), "center")
            self._text(s, self.f_mid, bn.sub, WHITE, (self.w // 2, self.h // 2 - 66), "center")

        if m.state == "serve" and m.server == "player":
            self._text(s, self.f_mid, "Your serve: swing a forehand", WHITE, (self.w // 2, self.h - 150), "center")
        elif m.state == "serve":
            self._text(s, self.f_text, "Bot serves...", DIM, (self.w // 2, self.h - 150), "center")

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
        else:
            self._text(s, self.f_small, "Put the paddle on the ball, swing", DIM, (rect.left + 16, rect.top + 58))
            line2 = "The paddle face aims the shot" if m.live is not None else "Early = cross-court, late = line"
            self._text(s, self.f_small, line2, DIM, (rect.left + 16, rect.top + 76))

        if keyboard and held_power > 0:
            self._bar(self.w // 2 - 120, self.h - 40, 240, held_power, AMBER)

        self._text(s, self.f_small, f"V view ({self.view.name})   P pause   Esc menu", DIM, (self.w - 18, 14), "topright")

    # ---- Frame ------------------------------------------------------------------
    def draw(self, m: Match, now: float, dt: float, input_status: str, keyboard: bool, held_power: float,
             hud: bool = True) -> None:
        s = self.screen
        b = m.ball
        self.spin_angle += dt * (6 + 30 * abs(b.spin) + 1.5 * b.speed_h()) * (1 if b.spin >= 0 else -1)
        for kind, x, y, z in m.events:
            if kind == "hit":
                self.flashes.append([x, y, z, 0.0])

        s.blit(self.far, (0, 0))
        self._bot(s, m, now)
        s.blit(self.table, (0, 0))

        far_side = b.y > ph.HALF_L
        far = self._fresh()
        self._markers(far, m, now, far=True)
        self._bot_arm_and_paddle(far, m, now)
        self._trail(far, [p for p in m.trail if p[1] > ph.HALF_L])
        if far_side:
            self._shadow(far, b.x, b.y, b.z)
            self._ball(far, b.x, b.y, b.z)
        s.blit(far, (0, 0))
        s.blit(self.net, (0, 0))

        near = self._fresh()
        self._markers(near, m, now, far=False)
        self._reach_band(near, m)
        self._hit_guide(near, m, now)
        self._trail(near, [p for p in m.trail if p[1] <= ph.HALF_L])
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
        self._player(s, m, now)
        if not far_side:
            self._ball(s, b.x, b.y, b.z, glow=False)
        if hud:
            self._hud(m, now, input_status, keyboard, held_power)

    # ---- Screens ------------------------------------------------------------------
    def dim(self, alpha=160):
        d = pygame.Surface((self.w, self.h), pygame.SRCALPHA)
        d.fill((8, 10, 20, alpha))
        self.screen.blit(d, (0, 0))

    def menu(self, level: str, input_name: str, board_status: str, assist: bool) -> None:
        s = self.screen
        self.dim(175)
        cx = self.w // 2
        self._text(s, self.f_big, "TABLE TENNIS", WHITE, (cx, 110), "center")
        self._text(s, self.f_mid, "the board is the paddle", BALL, (cx, 160), "center")
        rect = pygame.Rect(0, 0, 560, 400)
        rect.center = (cx, self.h // 2 + 50)
        self._card(rect)

        def row(y, title, items):
            self._text(s, self.f_small, title, DIM, (rect.left + 32, y))
            for i, (label, sel) in enumerate(items):
                r = pygame.Rect(rect.left + 32 + i * 170, y + 24, 154, 44)
                pygame.draw.rect(s, (60, 120, 200) if sel else (36, 44, 66), r, border_radius=10)
                self._text(s, self.f_text, label, WHITE, r.center, "center")

        y = rect.top + 26
        row(y, "OPPONENT", [(f"{i + 1}  {k.title()}", k == level) for i, k in enumerate(("easy", "medium", "hard"))])
        row(y + 92, "INPUT", [(f"{key}  {name}", name == input_name)
                              for key, name in (("K", "Keyboard"), ("B", "Board"), ("D", "Demo"))])
        row(y + 184, "MOVEMENT  (M)", [("Keys  A/D", not assist), ("Assist", assist)])
        if input_name == "Board":
            self._text(s, self.f_small, board_status, DIM, (rect.left + 32, y + 280))
        self._text(s, self.f_mid, "Enter  to play", GREEN, (cx, rect.bottom - 34), "center")
        self._text(s, self.f_small, "Move with A/D or arrows. Swing as the ring closes: early = cross-court, "
                   "late = down the line, power = depth.", DIM, (cx, rect.bottom + 24), "center")

    def calibration(self, prompt: str, heading: float) -> None:
        s = self.screen
        self.dim(150)
        cx = self.w // 2
        self._text(s, self.f_big, "CALIBRATE THE PADDLE", WHITE, (cx, self.h // 2 - 110), "center")
        self._text(s, self.f_mid, prompt, AMBER, (cx, self.h // 2 - 40), "center")
        # live dial: how far the paddle is turned
        w = 420
        pygame.draw.rect(s, (40, 48, 70), (cx - w // 2, self.h // 2 + 20, w, 10), border_radius=5)
        x = cx + max(-1.0, min(1.0, -heading / 45.0)) * w / 2
        pygame.draw.circle(s, WHITE, (x, self.h // 2 + 25), 11)
        self._text(s, self.f_small, f"turn {heading:+.0f} deg", DIM, (cx, self.h // 2 + 48), "midtop")
        self._text(s, self.f_small, "Press C during play to calibrate again", DIM, (cx, self.h // 2 + 80), "midtop")

    def paused(self) -> None:
        self.dim(140)
        self._text(self.screen, self.f_big, "PAUSED", WHITE, (self.w // 2, self.h // 2 - 20), "center")
        self._text(self.screen, self.f_text, "P to resume   Esc for menu", DIM, (self.w // 2, self.h // 2 + 30), "center")

    def game_over(self, m: Match) -> None:
        s = self.screen
        self.dim(170)
        win = m.winner == "player"
        cx = self.w // 2
        self._text(s, self.f_big, "YOU WIN" if win else "BOT WINS", GREEN if win else RED, (cx, 170), "center")
        self._text(s, self.f_score, f"{m.score['player']} : {m.score['bot']}", WHITE, (cx, 240), "center")
        st = m.stats
        attempts = st.hits + st.misses
        avg = sum(st.timing_abs_ms) / len(st.timing_abs_ms) if st.timing_abs_ms else 0
        rows = [("Returns", f"{st.hits} of {attempts}"),
                ("Clean hits", f"{st.clean}"), ("Weak hits", f"{st.weak}"),
                ("Average timing error", f"{avg:.0f} ms"), ("Longest rally", f"{st.longest_rally} shots")]
        rect = pygame.Rect(0, 0, 420, 40 + 34 * len(rows))
        rect.midtop = (cx, 290)
        self._card(rect)
        for i, (k, v) in enumerate(rows):
            y = rect.top + 22 + i * 34
            self._text(s, self.f_text, k, DIM, (rect.left + 28, y))
            self._text(s, self.f_text, v, WHITE, (rect.right - 28, y), "topright")
        self._text(s, self.f_mid, "Enter  play again     M  menu", WHITE, (cx, rect.bottom + 50), "center")
